"""BlockDescriptor type for describing a collection of (initial) state (parameterization) variables"""
abstract type State <: Variables end
abstract type States <: Variables end

function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where {B <: States}
    return @assert all(blocktypeof(subblk) <: State for subblk in subblocks(blk, layout)) "All direct subblocks of a States block must be of blocktype State"
end

"""BlockDescriptor type for describing a collection of control parameterization variables"""
abstract type Control <: Variables end
abstract type Controls <: Variables end

function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where {B <: Controls}
    return @assert all(blocktypeof(subblk) <: Control for subblk in subblocks(blk, layout)) "All direct subblocks of a Controls block must be of blocktype Control"
end

"""BlockDescriptor type for describing a collection of (localized) parameter variables"""
abstract type Parameter <: Variables end
abstract type Parameters <: Variables end

function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where {B <: Parameters}
    return @assert all(blocktypeof(subblk) <: Parameter for subblk in subblocks(blk, layout)) "All direct subblocks of a Parameters block must be of blocktype Parameter"
end

"""BlockDescriptor type of describing a collection of variables of a multiple shooting system, sorted by individual parameters, controls and states as opposed to being sorted by stage"""
abstract type ShootingCollections <: Variables end

function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where {B <: ShootingCollections}
    return @assert all(blocktypeof(subblk) <: Union{State, States, Control, Controls, Parameter, Parameters} for subblk in subblocks(blk, layout)) "All direct subblocks of a ShootingCollections must be Control(s), Parameter(s) or State(s)"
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
    return @assert sum(hessBlockSizes(layout)) == axlength(layout.ax)
end


"""A shooting boundary constraint block. Within `Matchings`, block order
associates each boundary with the next interval's dependent variables."""
abstract type Matching <: Constraints end


"""BlockDescriptor type for describing a section of constraints
that is made up of several Matching blocks"""
abstract type Matchings <: Constraints end
function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where {B <: Matchings}
    return @assert all(blocktypeof(subblk) <: Matching for subblk in subblocks(blk, layout)) "All direct subblocks of a Matchings block must be of blocktype Matching"
end
