module NLPlayoutsCorleone

using BlockSQP2.NLPlayouts
using ComponentArrays: ComponentArray, getaxes
using Random: default_rng
using SparseArrays: AbstractSparseMatrixCSC, nzrange, rowvals
import Corleone
import LuxCore

const Shooting = Union{Corleone.ShootingLayer, Corleone.EvaluationLayer}
const Blocks = Vector{Tuple{BlockDescriptor, AbstractVector}}
NLPlayouts.variable_ordering(::Union{Shooting, Corleone.CorleoneDynamicOptProblem{<:Shooting}}) =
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
        N_user_con = nothing, hessian_pattern = nothing)
    constraints, _ = isnothing(N_user_con) ? 
        Corleone.get_constraint_layout(layer, ps, st) :
        Corleone.get_constraint_layout(layer, ps, st; N_user_con)
    if isnothing(hessian_pattern) && layer isa Corleone.EvaluationLayer && !isnothing(layer.sparsity)
        hessian_pattern = layer.sparsity.hessian
    end
    return prelayouts(layer, ps, st, constraints, name, hessian_pattern)
end

function NLPlayouts.get_preLayouts(layer::Shooting; kwargs...)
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
    tree = shooting_ps isa NamedTuple ? shooting_ps : NamedTuple(shooting_ps)
    stages, _ = Corleone.get_shooting_layout(shooting, tree, shooting_st)
    keys(stages) == keys(constraints.state) || throw(ArgumentError("Variable and constraint shooting intervals differ."))

    matches = BlockDescriptor{nlpMatchings}(tag = Symbol(name, :_matchings))
    multiple = length(stages) > 1
    system = multiple ? BlockDescriptor{nlpShootingStages}(; tag = name, matchings = matches) : nothing
    hessians, matching_rows, other_rows = Blocks(), Blocks(), Blocks()
    stage_of = zeros(Int, length(packed))
    # Native condensing requires an identity (up to sign) Jacobian on the
    # dependent coordinates. A transformed reset need not satisfy this.
    transformed = BitSet()
    for (collection, columns, _) in Corleone.parameter_collections(shooting.initialcondition,
            shooting_ids.initialcondition, shooting_st.initialcondition)
        collection.transform isa Corleone.BoundedTransform || union!(transformed, columns.ps)
    end
    previous = BlockDescriptor[]
    for (k, interval) in enumerate(keys(stages))
        stage = stages[interval]
        rows = constraints.state[interval]
        dep = shooting_ids[stage.u0]
        free = shooting_ids[stage.p]
        hess = BlockDescriptor{nlpHess}(tag = Symbol(name, :_, interval), parent = system)
        blocks = Blocks()
        if k == 1
            free = vcat(dep, free)
            isempty(rows.u0) || throw(ArgumentError("Unexpected matching constraint at the initial boundary."))
        else
            length(dep) == length(rows.u0) || throw(DimensionMismatch("State matching rows and dependent variables differ at $interval."))
            isempty(dep) && throw(ArgumentError("Interval $interval has no state matching rows to condense."))
            isdisjoint(dep, transformed) || throw(ArgumentError("State elimination requires identity coordinates for dependent states at $interval."))
            match = BlockDescriptor{nlpMatching}(tag = Symbol(name, :_match_, k), parent = matches, input = previous)
            push!(matching_rows, (match, rows.u0))
            dependent = BlockDescriptor{nlpDependent}(tag = Symbol(name, :_dependent_, k), parent = hess, matching = match)
            push!(blocks, (dependent, dep))
        end
        if !isempty(free) || k == 1 || k < length(stages)
            push!(blocks, (BlockDescriptor{nlpFree}(tag = Symbol(name, :_free_, k), parent = hess), free))
        end
        for (_, columns) in blocks, column in columns
            iszero(stage_of[column]) || throw(ArgumentError("Variable $column occurs in multiple shooting intervals. Split shared parameter intervals before building a stage layout."))
            stage_of[column] = k
        end
        previous = first.(blocks)
        push!(hessians, (hess, blocks))
        isempty(rows.interior) || push!(other_rows, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_interior_, k)), rows.interior))
    end
    variables = multiple ? Blocks([(system, hessians)]) : hessians
    if layer isa Corleone.EvaluationLayer && !isempty(ids.evaluation)
        columns = collect(ids.evaluation)
        stage_of[columns] .= length(stages) + 1
        push!(variables, (BlockDescriptor{nlpHess}(tag = Symbol(name, :_evaluation)), columns))
    end
    all(!iszero, stage_of) || throw(ArgumentError("The shooting schedule leaves packed variables outside all intervals."))
    isnothing(pattern) || check_hessian(pattern, stage_of)
    constraints_layout = Blocks()
    if !isempty(constraints.user) || (!multiple && isempty(other_rows) && isempty(constraints.parameter))
        push!(constraints_layout, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_user)), constraints.user))
    end
    multiple && push!(constraints_layout, (matches, matching_rows))
    append!(constraints_layout, other_rows)
    isempty(constraints.parameter) || push!(constraints_layout, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_parameter_matches)), constraints.parameter))
    return variables, constraints_layout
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
