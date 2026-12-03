
"""BlockDescriptor type for describing a collection of (initial) state (parameterization) variables"""
abstract type State <: Variables end
abstract type States <: Variables end

function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where B <: States
    @assert all(blocktypeof(subblk) <: State for subblk in subblocks(blk, layout)) "All direct subblocks of a States block must be of blocktype State"
end
    
"""BlockDescriptor type for describing a collection of control parameterization variables"""
abstract type Control <: Variables end
abstract type Controls <: Variables end

function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where B <: Controls
    @assert all(blocktypeof(subblk) <: Control for subblk in subblocks(blk, layout)) "All direct subblocks of a Controls block must be of blocktype Control"
end

"""BlockDescriptor type for describing a collection of (localized) parameter variables"""
abstract type Parameter <: Variables end
abstract type Parameters <: Variables end

function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where B <: Parameters
    @assert all(blocktypeof(subblk) <: Parameter for subblk in subblocks(blk, layout)) "All direct subblocks of a Parameters block must be of blocktype Parameter"
end

"""BlockDescriptor type of describing a collection of variables of a multiple shooting system, sorted by individual parameters, controls and states as opposed to being sorted by stage"""
abstract type ShootingCollections <: Variables end

function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where B <: ShootingCollections
    @assert all(blocktypeof(subblk) <: Union{State, States, Control, Controls, Parameter, Parameters} for subblk in subblocks(blk, layout)) "All direct subblocks of a ShootingCollections must be Control(s), Parameter(s) or State(s)"
end    

"""BlockDescriptor type for describing a section of variables 
corresponding to a block of a block-diagonal Hessian"""
abstract type Hess <: Variables end

function hessBlockSizes(layout::Layout)
    hBlocks = sort_blocks!(blocks_of_type(Hess, layout), layout)
    length(hBlocks) == 0 && return [axlength(layout.ax)]
    return hBlocks .|> Base.Fix{2}(sublength, layout)
end

function hessBlockIndexZeroBased(layout::Layout)
    return cumsum(Int64[0, hessBlockSizes(layout)...])
end

function hessBlockIndexOneBased(layout::Layout)
    return cumsum(Int64[1, hessBlockSizes(layout)...])
end
hessBlockSizes(layout::NLPlayout) = hessBlockSizes(layout.vLayout)
hessBlockIndexZeroBased(layout::NLPlayout) = hessBlockIndexZeroBased(layout.vLayout)
hessBlockIndexOneBased(layout::NLPlayout) = hessBlockIndexOneBased(layout.vLayout)

function assert_Layout(::Type{Hess}, layout::Layout)
    @assert sum(hessBlockSizes(layout)) == axlength(layout.ax)
end



"""BlockDescriptor type for describing a section of constraints
that demands a set of variables be some function of other variables"""
abstract type Matching <: Constraints end

function BlockDescriptor{arg_T}(; kwargs...) where arg_T <: Matching
    @assert :input in keys(kwargs) "Matching blocks must have an :input attribute"
    @assert typeof(kwargs[:input]) <: AbstractVector ":input attribute of a Matching must be an AbstractVector"
    @assert all(blocktypeof(blk) <: Variables for blk in kwargs[:input]) "Inputs of a Matching must be Variable blocks"
    return BlockDescriptor{Btype{arg_T}}(; kwargs...)
end


"""BlockDescriptor type for describing a section of constraints
that is made up of several Matching blocks"""
abstract type Matchings <: Constraints end
function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where B <: Matchings
    @assert all(blocktypeof(subblk) <: Matching for subblk in subblocks(blk, layout)) "All direct subblocks of a Matchings block must be of blocktype Matching"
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
    for sub in subtypes[:end-1]
        if follows_stage
            @assert sub <: MultiStageMatching "Matchings/MultiStageMatchings must be followed by a MultiStageMatching"
            follows_stage = false
        else
            @assert sub <: Union{MultiStageMatching, Matchings, MultiStageMatchings} "MultiStageMatchings has invalid subblock"
            follows_stage = sub <: Union{Matchings, MultiStageMatchings}
        end
    end
    @assert !(follows_stage || subtypes[end] <: Union{Matchings, MultiStageMatchings})
end

