"""BlockDescriptor type for describing a system of variables with a sequence
of subsystems describing problem stages that are connected via stage matching
conditions. All direct children must the of blocktype Hess (e.g. a system of 
variables arising from a single shooting parameterization), ShootingStages 
(system of variables arising from a multiple shooting parameterization) or
MultiStage. 

It must have an attribute "matchings" referring to a constraint block of 
blocktype MultiStageMatchings, whose subblocks of blocktype MultiStageMatching
mark the matching conditions connecting the stages."""
abstract type MultiStage <: Variables end
function BlockDescriptor{arg_T}(; kwargs...) where arg_T <: MultiStage
    @assert :matchings in keys(kwargs) && blocktypeof(kwargs[:matchings]) <: MultiStageMatchings
    return BlockDescriptor{Btype{arg_T}}(; kwargs...)
end

"""BlockDescriptor type for describing a section of constraints
that matches two (multiple) shooting systems in a multistage problem."""
abstract type MultiStageMatching <: Constraints end

"""BlockDescriptor type for describing a section of constraints
that is a sequence of Matchings and StageMatching blocks"""
abstract type MultiStageMatchings <: Constraints end
function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where B <: MultiStageMatchings
    subtypes = [blocktypeof(subblk) for subblk in subblocks(blk, layout)]
    follows_stage = false
    for sub in subtypes
        if follows_stage
            @assert sub <: MultiStageMatching "Matchings/MultiStageMatchings must be followed by a MultiStageMatching"
            follows_stage = false
        else
            @assert sub <: Union{MultiStageMatching, Matchings, MultiStageMatchings} "MultiStageMatchings has invalid subblock"
            follows_stage = sub <: Union{Matchings, MultiStageMatchings}
        end
    end
end


function assert_Layout(BD::BlockDescriptor{B}, layout::NLPlayout) where {B <: MultiStage}
    stageblocks = subblocks(BD, layout.vLayout)
    @assert all(blocktypeof.(stageblocks) .<: Union{ShootingStages, Hess, MultiStage})
    
    __MP = tagmap(layout.vLayout)
    first_Hess_subblock(BD::BlockDescriptor{B}, layout::Layout) where {B <: Hess} = BD
    first_Hess_subblock(BD::BlockDescriptor{B}, layout::Layout) where {B <: ShootingStages} = first_subblock(BD, layout)
    first_Hess_subblock(BD::BlockDescriptor{B}, layout::Layout) where {B <: MultiStage} = first_Hess_subblock(first_subblock(BD, layout), layout)
    first_Hess_subblock(BD::BlockDescriptor{B}, layout::Layout) where {B} = error("Expected BlockDescriptor type of Hess, ShootingStages or MultiStage")
    
    depblocks = BlockDescriptor[]
    for SB in stageblocks[2:end]
        H = first_Hess_subblock(SB, layout.vLayout)
        Hsub = subblocks(H, layout.vLayout)
        @assert length(Hsub) == 2 && blocktypeof(first(Hsub)) <: Dependent
        push!(depblocks, first(Hsub))
    end
    
    matchblocks = filter(blk -> blocktypeof(blk) <: MultiStageMatching, subblocks(BD.attr[:matchings], layout.cLayout))
    @assert length(depblocks) == length(matchblocks) "MultiStage with $(length(depblocks)) stages, but only $(length(matchblocks)) matching conditions"
    
    for i = 1:length(depblocks)
        @assert sublength(depblocks[i], layout.vLayout) == sublength(matchblocks[i], layout.cLayout) "Output dimension of stage matching $(i) does not match size of initial dependent variable block of stage $(i)"
    end
end