module NLPlayoutsCorleone

using BlockSQP2.NLPlayouts
using ComponentArrays: ComponentArray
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
    ids = Corleone.layout_parameter_indices(ps)
    shooting, shooting_ids, shooting_st = Corleone.shooting_components(layer, ids, st)
    stages, _ = Corleone.shooting_layout(shooting, shooting_ids, shooting_st)
    transformed = Corleone.transformed_state_columns(shooting, shooting_ids, shooting_st)
    columns = Vector{Int}[]
    variables, matches, ordinary = shooting_blocks(stages, constraints.state, name, columns, transformed)
    if layer isa Corleone.EvaluationLayer
        evaluation = collect(ComponentArray(ids.evaluation))
        if !isempty(evaluation)
            push!(columns, evaluation)
            push!(variables, (BlockDescriptor{nlpHess}(tag = Symbol(name, :_evaluation)), evaluation))
        end
    end
    check_variable_partition(pattern, length(ComponentArray(ps)), columns)
    constraint_blocks = Blocks()
    if !isempty(constraints.user) || (isempty(matches) && isempty(ordinary) && isempty(constraints.parameter))
        push!(constraint_blocks, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_user)), constraints.user))
    end
    append!(constraint_blocks, matches, ordinary)
    add_constraints!(constraint_blocks, Symbol(name, :_parameter_matches), constraints.parameter)
    return variables, constraint_blocks
end

function add_constraints!(blocks, tag, rows)
    isempty(rows) || push!(blocks, (BlockDescriptor{nlpConstraints}(; tag), rows))
    return nothing
end

function shooting_blocks(stages, rows, name, columns, transformed;
        parent = nothing, matching_parent = nothing, linkage = 1:0)
    keys(stages) == keys(rows) || throw(ArgumentError("Variable and constraint shooting intervals differ."))
    multiple = length(stages) > 1
    matches = BlockDescriptor{nlpMatchings}(tag = Symbol(name, :_matchings), parent = matching_parent)
    system = multiple ? BlockDescriptor{nlpShootingStages}(; tag = name, parent, matchings = matches) : parent
    hessians, matching_rows, ordinary = Blocks(), Blocks(), Blocks()
    for (k, interval) in enumerate(keys(stages))
        (; u0, p) = stages[interval]
        matching = k == 1 ? linkage : rows[interval].u0
        dep, free = k == 1 && isempty(linkage) ? (Int[], vcat(u0, p)) : (u0, p)
        length(dep) == length(matching) ||
            throw(DimensionMismatch("State matching rows and dependent variables differ at $interval."))
        isdisjoint(dep, transformed) ||
            throw(ArgumentError("State elimination requires identity coordinates for dependent states at $interval."))
        if k > 1
            isempty(dep) && throw(ArgumentError("Interval $interval has no state matching rows to condense."))
            match = BlockDescriptor{nlpMatching}(tag = Symbol(name, :_match_, k), parent = matches)
            push!(matching_rows, (match, matching))
        end
        hessian = BlockDescriptor{nlpHess}(tag = Symbol(name, :_, interval), parent = system)
        blocks = Blocks()
        if !isempty(dep)
            dependent = BlockDescriptor{nlpDependent}(tag = Symbol(name, :_dependent_, k), parent = hessian)
            push!(blocks, (dependent, dep))
        end
        push!(blocks, (BlockDescriptor{nlpFree}(tag = Symbol(name, :_free_, k), parent = hessian), free))
        push!(columns, vcat(dep, free))
        push!(hessians, (hessian, blocks))
        add_constraints!(ordinary, Symbol(name, :_interior_, k), rows[interval].interior)
    end
    variables = multiple ? Blocks([(system, hessians)]) : hessians
    matchings = multiple ? Blocks([(matches, matching_rows)]) : Blocks()
    return variables, matchings, ordinary
end

"""
    get_preLayouts(stages::Corleone.Stages, ps, st; name=:multistage, nuser=0, nparameter=0, hessian_pattern)
    get_preLayouts(prob::CorleoneDynamicOptProblem{<:Corleone.Stages}; name=:multistage, hessian_pattern)

Build a layout from Corleone's multistage shooting and constraint layouts.
A `StageTransition` merges adjacent shooting intervals. An equality-constrained
`StageLinkage` starts a new shooting system with a dependent interface state.
For a bare container, `nuser` and `nparameter` count flattened user constraint
rows. A prepared problem supplies these counts automatically.

Supply a sparse `hessian_pattern` in original packed coordinates to check
that curvature stays within the resulting Hessian blocks. A transition that
reads earlier shooting intervals can violate this requirement.
"""
function NLPlayouts.get_preLayouts(prob::Corleone.CorleoneDynamicOptProblem{<:Corleone.Stages};
        name = :multistage, hessian_pattern = nothing)
    constraints, _ = Corleone.get_constraint_layout(prob)
    return multistage_prelayouts(prob.layer, prob.ps, prob.st, constraints, name, hessian_pattern)
end

function NLPlayouts.get_preLayouts(stages::Corleone.Stages, ps, st;
        name = :multistage, nuser::Integer = 0, nparameter::Integer = 0, hessian_pattern = nothing)
    constraints, _ = Corleone.get_constraint_layout(stages, ps, st; nuser, nparameter)
    return multistage_prelayouts(stages, ps, st, constraints, name, hessian_pattern)
end

function multistage_prelayouts(stages, ps, st, constraints, name, pattern)
    groups, _ = Corleone.get_shooting_layout(stages, ps, st)
    lower, upper = Corleone.linkage_constraint_bounds(stages)
    lower == upper && all(isfinite, lower) ||
        throw(ArgumentError("StageLinkage constraints must have finite equality bounds for condensing."))
    transformed = Corleone.transformed_state_columns(stages, Corleone.layout_parameter_indices(ps), st)
    columns = Vector{Int}[]
    phases, matching_rows, ordinary = Blocks(), Blocks(), Blocks()
    multiple = length(groups) > 1
    matchings = multiple ? BlockDescriptor{nlpMultiStageMatchings}(tag = Symbol(name, :_matchings)) : nothing
    system = multiple ? BlockDescriptor{nlpMultiStage}(; tag = name, matchings) : nothing
    add_constraints!(ordinary, Symbol(name, :_user), constraints.user)
    for key in keys(groups)
        group_name = Symbol(name, :_, key)
        linkage = constraints.linkage[key]
        if key != first(keys(groups))
            isempty(linkage) && throw(ArgumentError("StageLinkage before $key must supply an interface state."))
            match = BlockDescriptor{nlpMultiStageMatching}(parent = matchings, tag = Symbol(group_name, :_linkage))
            push!(matching_rows, (match, linkage))
        end
        variables, matches, remaining = shooting_blocks(groups[key], constraints.state[key], group_name,
            columns, transformed; parent = system, matching_parent = matchings, linkage)
        append!(phases, variables)
        append!(matching_rows, matches)
        append!(ordinary, remaining)
        add_constraints!(ordinary, Symbol(group_name, :_parameter_matches), constraints.parameter_matches[key])
    end
    add_constraints!(ordinary, Symbol(name, :_parameter), constraints.parameter)
    check_variable_partition(pattern, length(ComponentArray(ps)), columns)
    if multiple
        phases = Blocks([(system, phases)])
        matching_rows = Blocks([(matchings, matching_rows)])
    end
    isempty(matching_rows) && isempty(ordinary) &&
        push!(ordinary, (BlockDescriptor{nlpConstraints}(tag = Symbol(name, :_user)), constraints.user))
    return phases, append!(matching_rows, ordinary)
end

function check_variable_partition(pattern, n, columns)
    stage_of = zeros(Int, n)
    for (stage, block) in enumerate(columns), column in block
        iszero(stage_of[column]) ||
            throw(ArgumentError("Variable $column occurs in multiple shooting intervals. Split shared parameter intervals before building a stage layout."))
        stage_of[column] = stage
    end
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
