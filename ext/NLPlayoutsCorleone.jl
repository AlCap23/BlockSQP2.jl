module NLPlayoutsCorleone

using BlockSQP2.NLPlayouts
using ComponentArrays: ComponentArray, getaxes
using Random: default_rng
using SparseArrays: AbstractSparseMatrixCSC, nzrange, rowvals
import Corleone
import LuxCore

const Shooting = Union{Corleone.ShootingLayer, Corleone.EvaluationLayer}
const Blocks = Vector{Tuple{BlockDescriptor, AbstractVector}}
const CorleoneLayout = Union{Shooting, Corleone.Stages}
NLPlayouts.variable_ordering(::Union{CorleoneLayout, Corleone.CorleoneDynamicOptProblem{<:CorleoneLayout}}) =
    NLPlayouts.Ordering.stages

"""
    get_preLayouts(layer, ps, st; name=:shooting, nuser, hessian_pattern)
    get_preLayouts(prob::CorleoneDynamicOptProblem; name=:shooting, hessian_pattern)

Build stage-ordered blocks with one-based indices into Corleone's original
variable and constraint vectors. Boundary state matches are the elimination
targets. Interior resets, parameter matches and user constraints stay ordinary
constraints. The layer form describes shooting structure; callers adding their
own objectives or constraints must ensure their curvature is stage-local.
The prepared problem form checks Corleone's structural Lagrangian Hessian.
Supply a tighter structural `hessian_pattern` in original coordinates when
Corleone conservatively couples stages (for example for a linear callback).
"""
function NLPlayouts.get_preLayouts(layer::Shooting, ps, st; name = :shooting,
        nuser = nothing, hessian_pattern = nothing)
    constraints, _ = isnothing(nuser) ?
        Corleone.get_constraint_layout(layer, ps, st) :
        Corleone.get_constraint_layout(layer, ps, st; nuser)
    if isnothing(hessian_pattern) && layer isa Corleone.EvaluationLayer && !isnothing(layer.sparsity)
        hessian_pattern = layer.sparsity.hessian
    end
    return prelayouts(layer, ps, st, constraints, name, hessian_pattern)
end

function NLPlayouts.get_preLayouts(layer::CorleoneLayout; kwargs...)
    ps, st = LuxCore.setup(default_rng(), layer)
    return get_preLayouts(layer, ps, st; kwargs...)
end

function NLPlayouts.get_preLayouts(prob::Corleone.CorleoneDynamicOptProblem{<:Shooting};
        name = :shooting, hessian_pattern = nothing)
    constraints, _ = Corleone.get_constraint_layout(prob)
    if isnothing(hessian_pattern)
        layer = prob.layer
        hessian_pattern = if layer isa Corleone.EvaluationLayer && !isnothing(layer.sparsity)
            layer.sparsity.hessian
        else
            Corleone.lagrangian_hessian_sparsity(prob)
        end
    end
    return prelayouts(prob.layer, prob.ps, prob.st, constraints, name, hessian_pattern)
end

function prelayouts(layer, ps, st, constraints, name, pattern)
    # ComponentArray packs in field order. Lift shooting-local indices back
    # to the outer parameter tree, including reordered evaluation wrappers.
    packed = ComponentArray(ps)
    ids = ComponentArray(collect(eachindex(packed)), getaxes(packed))
    shooting, shooting_ps, shooting_st = Corleone.shooting_components(layer, ps, st)
    shooting_ids = layer isa Corleone.EvaluationLayer ? ids.shooting : ids
    stage_of = zeros(Int, length(packed))
    variables, matches, other_rows, nintervals = shooting_blocks(
        shooting, shooting_ps, shooting_st, shooting_ids, constraints, name, stage_of)
    if layer isa Corleone.EvaluationLayer && !isempty(ids.evaluation)
        columns = collect(ids.evaluation)
        stage_of[columns] .= nintervals + 1
        push!(variables, (BlockDescriptor{nlpHess}(tag = Symbol(name, :_evaluation)), columns))
    end
    check_variable_partition(pattern, stage_of)
    constraints_layout = Blocks()
    if !isempty(constraints.user) || (isempty(matches) && isempty(other_rows))
        push!(constraints_layout, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_user)), constraints.user))
    end
    append!(constraints_layout, matches, other_rows)
    return variables, constraints_layout
end

function shooting_blocks(shooting, shooting_ps, shooting_st, shooting_ids, constraints, name, stage_of;
        parent = nothing, matching_parent = nothing, incoming = Int[], outgoing_parameters = Int[],
        column_stage_offset = 0, row_offset = 0)
    tree = shooting_ps isa NamedTuple ? shooting_ps : NamedTuple(shooting_ps)
    stages, _ = Corleone.get_shooting_layout(shooting, tree, shooting_st)
    keys(stages) == keys(constraints.state) || throw(ArgumentError("Variable and constraint shooting intervals differ."))

    matches = BlockDescriptor{nlpMatchings}(tag = Symbol(name, :_matchings), parent = matching_parent)
    multiple = length(stages) > 1
    system = multiple ? BlockDescriptor{nlpShootingStages}(; tag = name, parent, matchings = matches) : parent
    hessians, matching_rows, other_rows = Blocks(), Blocks(), Blocks()
    # Native condensing requires an identity (up to sign) Jacobian on the
    # dependent coordinates. A transformed reset need not satisfy this.
    transformed = BitSet()
    for (collection, columns, _) in Corleone.parameter_collections(shooting.initialcondition,
            shooting_ids.initialcondition, shooting_st.initialcondition)
        collection.transform isa Corleone.BoundedTransform || union!(transformed, columns.ps)
    end
    for (k, interval) in enumerate(keys(stages))
        stage = stages[interval]
        rows = constraints.state[interval]
        dep = shooting_ids[stage.u0]
        free = shooting_ids[stage.p]
        hess = BlockDescriptor{nlpHess}(tag = Symbol(name, :_, interval), parent = system)
        blocks = Blocks()
        if k == 1
            free = vcat(dep, free)
            dep = incoming
            isempty(rows.u0) || throw(ArgumentError("Unexpected matching constraint at the initial boundary."))
        else
            length(dep) == length(rows.u0) || throw(DimensionMismatch("State matching rows and dependent variables differ at $interval."))
            isempty(dep) && throw(ArgumentError("Interval $interval has no state matching rows to condense."))
            isdisjoint(dep, transformed) || throw(ArgumentError("State elimination requires identity coordinates for dependent states at $interval."))
            match = BlockDescriptor{nlpMatching}(tag = Symbol(name, :_match_, k), parent = matches)
            push!(matching_rows, (match, rows.u0 .+ row_offset))
        end
        if !isempty(dep)
            dependent = BlockDescriptor{nlpDependent}(tag = Symbol(name, :_dependent_, k), parent = hess)
            push!(blocks, (dependent, dep))
        end
        k == length(stages) && (free = vcat(free, outgoing_parameters))
        push!(blocks, (BlockDescriptor{nlpFree}(tag = Symbol(name, :_free_, k), parent = hess), free))
        for (_, columns) in blocks, column in columns
            iszero(stage_of[column]) || throw(ArgumentError("Variable $column occurs in multiple shooting intervals. Split shared parameter intervals before building a stage layout."))
            stage_of[column] = column_stage_offset + k
        end
        push!(hessians, (hess, blocks))
        isempty(rows.interior) || push!(other_rows, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_interior_, k)), rows.interior .+ row_offset))
    end
    variables = multiple ? Blocks([(system, hessians)]) : hessians
    matchings = multiple ? Blocks([(matches, matching_rows)]) : Blocks()
    isempty(constraints.parameter) || push!(other_rows,
        (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_parameter_matches)), constraints.parameter .+ row_offset))
    return variables, matchings, other_rows, length(stages)
end

"""
    get_preLayouts(stages::Corleone.Stages, ps, st; name=:multistage, nuser=0, nparameter=0, hessian_pattern)
    get_preLayouts(prob::CorleoneDynamicOptProblem{<:Corleone.Stages}; name=:multistage, hessian_pattern)

Build a multistage layout for shooting phases connected by equality-constrained
`StageLinkage` layers. Each interface state belongs to the next phase; tunable
linkage parameters belong to the preceding phase's final interval. User path
constraints and parameter constraints are kept outside the matching groups.

For a bare container, `nuser` and `nparameter` count the flattened path and
parameter constraints. A prepared problem supplies these counts automatically.
Objectives and constraints must have stage-local curvature. Corleone currently
does not generate structural Hessians for `Stages`; supply a sparse
`hessian_pattern` in original packed coordinates to check this property.
"""
function NLPlayouts.get_preLayouts(prob::Corleone.CorleoneDynamicOptProblem{<:Corleone.Stages};
        name = :multistage, hessian_pattern = nothing)
    nuser = sum(prob.constraints.path; init = 0) do (_, f, tidx, series)
        if isnothing(tidx)
            # Corleone compiles a timed expression into a literal vector.
            return length(f.components)
        end
        return series ? length(tidx) : 1
    end
    nlink = Corleone.get_number_of_linkage_constraints(prob.layer)
    nparameter = length(prob.lcons) - nuser - prob.nshooting - nlink
    nshooting = Corleone.get_number_of_shooting_constraints(prob.layer, prob.ps, prob.st)
    nshooting == prob.nshooting || throw(ArgumentError("Shooting layout changed; reconstruct CorleoneDynamicOptProblem."))
    return get_preLayouts(prob.layer, prob.ps, prob.st; name, nuser, nparameter, hessian_pattern)
end

function NLPlayouts.get_preLayouts(stages::Corleone.Stages, ps, st;
        name = :multistage, nuser::Integer = 0, nparameter::Integer = 0, hessian_pattern = nothing)
    layers = stages.layers
    if isempty(layers) || iseven(length(layers)) ||
            !all(layer -> layer isa Corleone.ShootingLayer, layers[1:2:end]) ||
            !all(layer -> layer isa Corleone.StageLinkage, layers[2:2:end])
        throw(ArgumentError("A multistage layout requires shooting phases separated by StageLinkage equalities."))
    end
    nuser >= 0 && nparameter >= 0 || throw(ArgumentError("Constraint counts must be nonnegative."))
    names = Corleone._multistage_keys(stages)
    packed = ComponentArray(ps)
    ids = ComponentArray(collect(eachindex(packed)), getaxes(packed))
    stage_of = zeros(Int, length(packed))
    matching_group = BlockDescriptor{nlpMultiStageMatchings}(tag = Symbol(name, :_matchings))
    system = BlockDescriptor{nlpMultiStage}(; tag = name, matchings = matching_group)
    phases, matching_rows, other_rows = Blocks(), Blocks(), Blocks()
    nuser > 0 && push!(other_rows, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_user)), 1:nuser))
    row_offset = nuser
    link_offset = nuser + Corleone.get_number_of_shooting_constraints(stages, ps, st)
    interval_offset = 0
    for i in 1:2:length(layers)
        layer = layers[i]
        key = names[i]
        phase_name = Symbol(name, :_, key)
        phase_ps, phase_st = getproperty(ps, key), getproperty(st, key)
        phase_ids = getproperty(ids, key)
        incoming = Int[]
        if i > 1
            link = layers[i - 1]
            width = length(link.u0)
            width > 0 && width == length(layer.problem.u0) ||
                throw(ArgumentError("StageLinkage before $key must supply the full initial state."))
            first(link.bounds) == last(link.bounds) ||
                throw(ArgumentError("StageLinkage before $key must have equality bounds."))
            incoming = getproperty(ids, names[i - 1]).u0
            match = BlockDescriptor{nlpMultiStageMatching}(parent = matching_group, tag = Symbol(phase_name, :_linkage))
            push!(matching_rows, (match, (link_offset + 1):(link_offset + width)))
            link_offset += width
        end
        outgoing_parameters = i < length(layers) && !isempty(layers[i + 1].θ) ?
            getproperty(ids, names[i + 1]).θ : Int[]
        constraints, _ = Corleone.get_constraint_layout(layer, phase_ps, phase_st)
        variables, matches, remaining, nintervals = shooting_blocks(
            layer, phase_ps, phase_st, phase_ids, constraints, phase_name, stage_of;
            parent = system, matching_parent = matching_group, incoming, outgoing_parameters,
            column_stage_offset = interval_offset, row_offset)
        append!(phases, variables)
        append!(matching_rows, matches)
        append!(other_rows, remaining)
        row_offset += last(constraints.parameter)
        interval_offset += nintervals
    end
    if nparameter > 0
        parameter_rows = (link_offset + 1):(link_offset + nparameter)
        push!(other_rows, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_parameter)), parameter_rows))
    end
    check_variable_partition(hessian_pattern, stage_of)
    return Blocks([(system, phases)]), vcat(Blocks([(matching_group, matching_rows)]), other_rows)
end

function check_variable_partition(pattern, stage_of)
    all(!iszero, stage_of) || throw(ArgumentError("The shooting schedule leaves packed variables outside all intervals."))
    isnothing(pattern) || check_hessian(pattern, stage_of)
end

function check_hessian(pattern::AbstractSparseMatrixCSC, stage_of)
    n = length(stage_of)
    size(pattern) == (n, n) || throw(DimensionMismatch("Expected a $n by $n structural Lagrangian Hessian."))
    for j in axes(pattern, 2), p in nzrange(pattern, j)
        i = rowvals(pattern)[p]
        stage_of[i] == stage_of[j] || throw(ArgumentError("Hessian pattern couples variables $i and $j across blocks. A stage-block Hessian requires stage-local curvature."))
    end
end

end
