using .NLPlayouts

"""
    to_nlplayout(layout; kwargs...) -> NLPlayout

Read a layout from another package as an `NLPlayout`. An `NLPlayout` is returned
as is. With BlockOptStructures.jl loaded, a `BlockOptStructures.NLPLayout` is converted
(keywords `parameter_copies = :free | :dependent` and `globals = :error | :block`).
The `layout` keyword of the Optimization.jl interface accepts anything this
function reads.
"""
to_nlplayout(layout::NLPlayout; kwargs...) = layout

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
    constraint_blocks = unique(
        [
            something(condenser_constraint_block(block), block)
                for block in simple_blocks(constraints) if sublength(block, constraints) > 0
        ]
    )
    hessians = sort_blocks!(blocks_of_type(nlpHess, variables), variables)
    blocks = create_vblocks(layout)
    targets = condensing_target[]
    for system in systems
        matching_group = system.attr[:matchings]
        first_matching = findfirst(block -> has_parent(block, matching_group), constraint_blocks)
        isnothing(first_matching) && continue
        last_matching = findlast(block -> has_parent(block, matching_group), constraint_blocks)
        first_variable = findfirst(block -> has_parent(block, system), variable_blocks)
        last_variable = findlast(block -> has_parent(block, system), variable_blocks)
        push!(
            targets, condensing_target(
                last_matching - first_matching + 1, first_variable - 1, last_variable,
                first_matching - 1, last_matching
            )
        )
    end
    isempty(targets) && return (nothing,)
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
function PartialCondenser(
        layout::NLPlayout, N_pcond::Union{Integer, Nothing} = nothing,
        add_dep_bounds::Integer = 1; split_policy::Symbol = :global
    )
    args = create_condenser_args(layout; split_policy)
    first(args) === nothing && return nothing
    max_splits = minimum(target -> max(1, fld(target.n_stages, 2)), last(args))
    splits = something(N_pcond, min(4, max_splits))
    1 <= splits <= max_splits ||
        throw(ArgumentError("N_pcond must be between 1 and $max_splits for this layout and split policy."))
    return PartialCondenser(args..., Int(splits), Int(add_dep_bounds))
end
