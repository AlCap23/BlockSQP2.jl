"""
Read the stage structure that BlockOptStructures.jl derives from an NLP (an
`BlockOptStructures.NLPLayout`) as a BlockSQP2 `NLPlayout`: chains of stages become
shooting systems, linked systems become a `MultiStage`, every stage becomes one
Hessian block with its dependent and free columns, and continuity rows become
matchings. Parameter copies stay free columns by default.
"""
module BlockOptStructuresExt

using BlockSQP2: BlockSQP2, Condenser, PartialCondenser
using BlockSQP2.NLPlayouts: NLPlayouts, BlockDescriptor, Layout, NLPlayout, nlpHess, nlpFree,
    nlpDependent, nlpShootingStages, nlpMatchings, nlpMatching, nlpMultiStage,
    nlpMultiStageMatchings, nlpMultiStageMatching, nlpConstraints
import BlockOptStructures as SS
using BlockOptStructures: condensing_description, nstages, stage_columns, continuity_rows,
    stage_rows, is_system_link, global_columns, global_rows

const Blocks = Vector{Tuple{BlockDescriptor, AbstractVector}}

# Solver-side plan derived from the core: chains of stages in solver order, with the
# eliminated (dependent) and remaining (free) columns of every stage.
struct Plan
    chains::Vector{Vector{Int}}           # stages of every chain, in solver order
    segments::Vector{Vector{UnitRange{Int}}}  # per chain: subsystem ranges (indices into the chain)
    dep::Vector{Vector{Int}}              # per stage: eliminated columns (ordered like rows)
    deprows::Vector{Vector{Int}}          # per stage: the rows eliminating them
    free::Vector{Vector{Int}}             # per stage: free columns (incl. kept dependents)
    ordinary::Vector{Vector{Int}}         # per stage: rows kept as constraints
    globals::Vector{Int}
    global_rows::Vector{Int}
end

function check_options(parameter_copies::Symbol, globals::Symbol)
    parameter_copies in (:free, :dependent) ||
        throw(ArgumentError("parameter_copies must be :free or :dependent."))
    globals in (:error, :block) || throw(ArgumentError("globals must be :error or :block."))
    return nothing
end

function plan(s::SS.NLPLayout, parameter_copies::Symbol, globals::Symbol)
    if !isempty(global_columns(s)) && globals === :error
        g = global_columns(s)
        throw(ArgumentError("The structure has $(length(g)) global columns ($(join(first(g, 6), ", "))$(length(g) > 6 ? ", …" : "")) coupled to all stages; BlockSQP2's block-diagonal Hessian cannot represent them. Segment the parameters per interval (Corleone: add_parameter_segments!) or call to_nlplayout(s; globals = :block) to append them as one Hessian block (the coupling is then dropped by the approximation)."))
    end
    S = nstages(s)
    desc = condensing_description(s; across_systems = true, eliminate_copies = parameter_copies === :dependent)
    dep = [Int[] for _ in 1:S]
    deprows = [Int[] for _ in 1:S]
    for c in desc.chains, i in eachindex(c.stages)
        k = c.stages[i]
        r = c.ptr[i]:(c.ptr[i + 1] - 1)
        append!(dep[k], c.eliminated[r])
        append!(deprows[k], c.rows[r])
    end
    free = [Int[] for _ in 1:S]
    ordinary = [Int[] for _ in 1:S]
    for k in 1:S
        eliminated = Set(dep[k])
        for j in stage_columns(s, k)
            j in eliminated || push!(free[k], j)
        end
        sort!(free[k])
        rows = Set(deprows[k])
        for r in continuity_rows(s, k)
            r in rows || push!(ordinary[k], r)
        end
        append!(ordinary[k], stage_rows(s, k))
        sort!(ordinary[k])
    end
    # chains with matchings first (causal order of heads), then isolated stages
    long = [c.stages for c in desc.chains if length(c.stages) > 1]
    short = [c.stages for c in desc.chains if length(c.stages) == 1]
    chains = vcat(long, short)
    segments = map(chains) do st
        segs = UnitRange{Int}[]
        start = 1
        for i in 2:length(st)
            if is_system_link(s, st[i])
                push!(segs, start:(i - 1))
                start = i
            end
        end
        push!(segs, start:length(st))
        segs
    end
    return Plan(chains, segments, dep, deprows, free, ordinary, copy(global_columns(s)), copy(global_rows(s)))
end

tag(parts...) = Symbol(parts...)

function BlockSQP2.to_nlplayout(s::SS.NLPLayout; parameter_copies::Symbol = :free, globals::Symbol = :error)
    check_options(parameter_copies, globals)
    p = plan(s, parameter_copies, globals)
    variables = Blocks()
    matchings = Blocks()
    ordinary = Blocks()
    hess(k, parent) = begin
        h = BlockDescriptor{nlpHess}(tag = tag(:stage_, k), parent = parent)
        sub = Blocks()
        isempty(p.dep[k]) || push!(sub, (BlockDescriptor{nlpDependent}(tag = tag(:stage_, k, :_dependent), parent = h), p.dep[k]))
        push!(sub, (BlockDescriptor{nlpFree}(tag = tag(:stage_, k, :_free), parent = h), p.free[k]))
        (h, sub)
    end
    for (ci, st) in enumerate(p.chains)
        if length(st) == 1
            push!(variables, hess(only(st), nothing))
            continue
        end
        segs = p.segments[ci]
        multi = length(segs) > 1
        msm = multi ? BlockDescriptor{nlpMultiStageMatchings}(tag = tag(:chain_, ci, :_matchings)) : nothing
        system = multi ? BlockDescriptor{nlpMultiStage}(; tag = tag(:chain_, ci), matchings = msm) : nothing
        vsys = Blocks()
        msys = Blocks()
        for (si, seg) in enumerate(segs)
            stages = st[seg]
            if si > 1
                k = first(stages)
                push!(msys, (BlockDescriptor{nlpMultiStageMatching}(tag = tag(:stage_, k, :_link), parent = msm), p.deprows[k]))
            end
            if length(stages) == 1
                push!(vsys, hess(only(stages), system))
                continue
            end
            mt = BlockDescriptor{nlpMatchings}(tag = tag(:chain_, ci, :_system_, si, :_matchings), parent = msm)
            sh = BlockDescriptor{nlpShootingStages}(; tag = tag(:chain_, ci, :_system_, si), parent = system, matchings = mt)
            hs = Blocks()
            ms = Blocks()
            for (i, k) in enumerate(stages)
                push!(hs, hess(k, sh))
                i > 1 && push!(ms, (BlockDescriptor{nlpMatching}(tag = tag(:stage_, k, :_matching), parent = mt), p.deprows[k]))
            end
            push!(vsys, (sh, hs))
            push!(msys, (mt, ms))
        end
        if multi
            push!(variables, (something(system), vsys))
            push!(matchings, (something(msm), msys))
        else
            append!(variables, vsys)
            append!(matchings, msys)
        end
    end
    for st in p.chains, k in st
        isempty(p.ordinary[k]) || push!(ordinary, (BlockDescriptor{nlpConstraints}(tag = tag(:stage_, k, :_constraints)), p.ordinary[k]))
    end
    if !isempty(p.globals)
        h = BlockDescriptor{nlpHess}(tag = :globals)
        push!(variables, (h, Blocks([(BlockDescriptor{nlpFree}(tag = :globals_free, parent = h), p.globals)])))
    end
    isempty(p.global_rows) || push!(ordinary, (BlockDescriptor{nlpConstraints}(tag = :global_constraints), p.global_rows))
    constraints = vcat(matchings, ordinary)
    isempty(constraints) && push!(constraints, (BlockDescriptor{nlpConstraints}(tag = :constraints), Int[]))
    return NLPlayout(
        Layout(variables; ordering = NLPlayouts.Ordering.stages), Layout(constraints)
    )
end

BlockSQP2.Condenser(s::SS.NLPLayout, add_dep_bounds::Integer = 1) =
    Condenser(BlockSQP2.to_nlplayout(s), add_dep_bounds)

BlockSQP2.PartialCondenser(
    s::SS.NLPLayout, N_pcond::Union{Integer, Nothing} = nothing,
    add_dep_bounds::Integer = 1; split_policy::Symbol = :global
) = PartialCondenser(BlockSQP2.to_nlplayout(s), N_pcond, add_dep_bounds; split_policy)

end
