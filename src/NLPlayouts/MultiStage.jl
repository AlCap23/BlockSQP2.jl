abstract type MultiStage <: Variables end

function BlockDescriptor{arg_T}(; kwargs...) where arg_T <: MultiStage
    @assert :matchings in keys(kwargs) && blocktypeof(kwargs[:matchings]) <: MultiStageMatchings
    return BlockDescriptor{Btype{ShootingStages}}(; kwargs...)
end



function assert_Layout(BD::BlockDescriptor{B}, layout::NLPlayout) where {B <: MultiStage}
    stageblocks = subblocks(BD, layout.vLayout)
    @assert all(isa.(blocktypeof.(stageblocks), Union{Type{ShootingStages}, Type{Hess}, Type{MultiStage}}))
    
    __MP = tagmap(layout.vLayout)
    first_Hess_subblock(BD::BlockDescriptor{B}, layout::Layout) where {B <: Hess} = BD
    first_Hess_subblock(BD::BlockDescriptor{B}, layout::Layout) where {B <: ShootingStages} = first_subblock(BD, layout)
    first_Hess_subblock(BD::BlockDescriptor{B}, layout::Layout) where {B <: MultiStage} = first_Hess_subblock(first_subblock(BD, layout), layout)
    function first_Hess_subblock(BD::BlockDescriptor{B}, layout::Layout) where {B}
        error("Expected BlockDescriptor type of Hess, ShootingStages or MultiStage")
    end
    
    depblocks = BlockDescriptor[]
    for SB in Base.tail(stageblocks)
        H = first_Hess_subblock(SB, layout.vLayout)
        Hsub = subblocks(H, layout.vLayout)
        @assert length(Hsub) == 2 && blocktypeof(first(Hsub)) <: Dependent
        push!(depblocks, first(Hsub))
    end
    
    matchblocks = filter(blk -> blocktypeof(blk) <: MultiStageMatching, subblocks(BD.attr[:matchings], layout.cLayout))
    @assert length(depblocks) == length(matchblocks) "MultiStage with $(length(depblocks)) stages, but only $(length(matchblocks)) matching conditions"
    
    for i = 1:length(depblocks)
        @assert sublength(depblocks[i], layout.vLayout) == sublength(matchblocks[i], layout.cLayout) "Output dimension of matching $(i) does not match size of dependent input variable block $(i)"
    end
end