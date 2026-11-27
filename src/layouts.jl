using .NLPlayouts

"""
Create vblocks (variable block information) for blockSQP on the C++ side.
"""
function create_vblocks(nlpLayout::NLPlayout)
    return simple_blocks(nlpLayout.vLayout) .|> blk -> vblock(sublength(blk, nlpLayout.vLayout), has_parent_type(blk, nlpDependent), false)
end

function create_condenser_args(nlpLayout::NLPlayout)
    Dtargets = filter(blk -> (blocktypeof(blk) <: nlpShootingStages), nlpLayout.vLayout.blocks)
    if length(Dtargets) == 0
        return (nothing,)
    end
    
    Dmatchings = [DT.attr[:matchings] for DT in Dtargets]
    
    cBlocks = simple_blocks(nlpLayout.cLayout)
    vBlocks = simple_blocks(nlpLayout.vLayout)
    hBlocks = blocks_of_type(nlpHess, nlpLayout.vLayout)
    
    vblocks_args = [(size = sublength(blk, nlpLayout.vLayout), dependent = [false], bounds_implicit = [false]) for blk in vBlocks]
    cblocks = cBlocks .|> blk -> cblock(sublength(blk, nlpLayout.cLayout))
    hsizes = hBlocks .|> blk -> sublength(blk, nlpLayout.vLayout)
    
    targets = condensing_target[]
    for DT in Dtargets
        h0 = hBlocks[findfirst(Base.Fix{2}(has_parent, DT), hBlocks)]
        
        i0 = findfirst(Base.Fix{2}(has_parent, DT), vBlocks)
        i1 = findlast(Base.Fix{2}(has_parent, DT), vBlocks)
        for i in i0:i1
            vblocks_args[i].dependent[1] = has_parent_type(vBlocks[i], nlpDependent)
        end
        j0 = findfirst(Base.Fix{2}(has_parent, DT.attr[:matchings]), cBlocks)
        j1 = findlast(Base.Fix{2}(has_parent, DT.attr[:matchings]), cBlocks)
        N = count(Base.Fix{2}(has_parent, DT), hBlocks) - 1
        
        push!(targets, condensing_target(N, i0-1, i1, j0-1, j1)) 
    end
    
    vblocks = vblocks_args .|> blk->vblock(blk.size, blk.dependent[1], blk.bounds_implicit[1])
    return vblocks, cblocks, hsizes, targets
end

function Condenser(nlpLayout::NLPlayout, add_dep_bounds::Integer = 1)
    @warn "Creating a Condenser from an NLPlayout is highly experimental for now"
    return Condenser(create_condenser_args(nlpLayout)..., add_dep_bounds)
end

function PartialCondenser(nlpLayout::NLPlayout, N_pcond::INT_T, add_dep_bounds::INT_T = 1) where INT_T <: Integer
    @warn "Creating a (Partial)Condenser from an NLPlayout is highly experimental for now"
    return PartialCondenser(create_condenser_args(nlpLayout)..., N_pcond, add_dep_bounds)
end