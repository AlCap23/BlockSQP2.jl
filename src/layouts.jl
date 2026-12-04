using .NLPlayouts

"""
Create vblocks (variable block information) for blockSQP on the C++ side.
"""
function create_vblocks(nlpLayout::NLPlayout)
    return simple_blocks(nlpLayout.vLayout) .|> blk -> vblock(sublength(blk, nlpLayout.vLayout), has_parent_type(blk, nlpDependent), false)
end

# Native condensing consumes one constraint block per matching, even when
# that matching describes its rows using several child blocks.
function condenser_constraint_block(block)
    while !isnothing(block)
        blocktypeof(block) <: Union{nlpMatching, nlpMultiStageMatching} && return block
        block = block.parent
    end
    return nothing
end

function create_condenser_args(layout::NLPlayout; split_policy::Symbol = :global)
    split_policy in (:global, :subsystems) ||
        throw(ArgumentError("split_policy must be :global or :subsystems."))
    variables, constraints = layout.vLayout, layout.cLayout
    systems = if split_policy === :subsystems
        blocks_of_type(nlpShootingStages, variables)
    else
        filter(variables.blocks) do block
            blocktypeof(block) <: Union{nlpShootingStages, nlpMultiStage} &&
                (isnothing(block.parent) || !has_parent_subtype(block.parent, nlpMultiStage))
        end |> collect
    end
    sort_blocks!(systems, variables)
    isempty(systems) && return (nothing,)

    variable_blocks = simple_blocks(variables)
    constraint_blocks = unique([something(condenser_constraint_block(block), block)
        for block in simple_blocks(constraints)])
    hessians = sort_blocks!(blocks_of_type(nlpHess, variables), variables)
    blocks = create_vblocks(layout)
    targets = condensing_target[]
    # A zero-width free block separates consecutive dependent-only intervals
    # for the native scanner, which recognizes intervals by the alternating flags.
    separators = BitSet()
    for system in systems
        stages = filter(block -> has_parent(block, system), hessians)
        nlinks = length(stages) - 1
        nlinks > 0 || continue
        matching_group = system.attr[:matchings]
        matching_indices = findall(block -> has_parent(block, matching_group), constraint_blocks)
        length(matching_indices) == nlinks && last(matching_indices) - first(matching_indices) + 1 == nlinks ||
            throw(ArgumentError("Condensing target $(system.tag) needs one contiguous matching block per shooting boundary."))

        first_variable = findfirst(block -> has_parent(block, system), variable_blocks)
        last_variable = findlast(block -> has_parent(block, system), variable_blocks)
        for (i, stage) in enumerate(stages)
            leaves = findall(block -> block == stage || has_parent(block, stage), variable_blocks)
            stage_blocks = view(blocks, leaves)
            first_free = findfirst(block -> !block.dependent, stage_blocks)
            last_dependent = isnothing(first_free) ? length(leaves) : first_free - 1
            all(block -> !block.dependent, stage_blocks[(last_dependent + 1):end]) ||
                throw(ArgumentError("Dependent variables must precede free variables in $(stage.tag)."))
            if i > 1
                matching = constraint_blocks[matching_indices[i - 1]]
                ndep = sum(block -> block.size, stage_blocks[1:last_dependent]; init = 0)
                ndep > 0 && ndep == sublength(matching, constraints) ||
                    throw(ArgumentError("Matching $(matching.tag) does not match the dependent variables of $(stage.tag)."))
            end
            if isnothing(first_free) && i < length(stages)
                push!(separators, last(leaves))
            end
        end
        push!(targets, condensing_target(nlinks, first_variable - 1, last_variable,
            first(matching_indices) - 1, last(matching_indices)))
    end
    isempty(targets) && return (nothing,)

    if !isempty(separators)
        native_blocks = vblock[]
        offsets = zeros(Int, length(blocks) + 1)
        for (i, block) in enumerate(blocks)
            push!(native_blocks, block)
            i in separators && push!(native_blocks, vblock(0, false, false))
            offsets[i + 1] = length(native_blocks)
        end
        blocks = native_blocks
        targets = [condensing_target(target.n_stages, offsets[target.vblock_start + 1],
            offsets[target.vblock_end + 1], target.cblock_start, target.cblock_end) for target in targets]
    end
    cblocks = [cblock(sublength(block, constraints)) for block in constraint_blocks]
    hsizes = [sublength(block, variables) for block in hessians]
    return blocks, cblocks, hsizes, targets
end

"""Condense every shooting chain, including stage transitions inside a `MultiStage`."""
function Condenser(layout::NLPlayout, add_dep_bounds::Integer = 1)
    args = create_condenser_args(layout)
    return first(args) === nothing ? nothing : Condenser(args..., Int(add_dep_bounds))
end

"""
    PartialCondenser(layout, N_pcond=nothing, add_dep_bounds=1; split_policy=:global)

With `:global`, split each complete shooting chain, including any stage
transitions. With `:subsystems`, retain the stage transitions as constraints
and split each `ShootingStages` subsystem independently. `N_pcond` is the
number of pieces per target. Use `1` to condense each selected target without
splitting it. By default, use up to four pieces that each eliminate at least
one matching row block.
"""
function PartialCondenser(layout::NLPlayout, N_pcond::Union{Integer, Nothing} = nothing,
        add_dep_bounds::Integer = 1; split_policy::Symbol = :global)
    args = create_condenser_args(layout; split_policy)
    first(args) === nothing && return nothing
    max_splits = minimum(target -> max(1, fld(target.n_stages, 2)), last(args))
    splits = something(N_pcond, min(4, max_splits))
    1 <= splits <= max_splits ||
        throw(ArgumentError("N_pcond must be between 1 and $max_splits for this layout and split policy."))
    return PartialCondenser(args..., Int(splits), Int(add_dep_bounds))
end
