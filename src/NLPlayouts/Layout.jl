"""
$(TYPEDEF)
A generic type to store structure information of a nonlinear program,
e.g. Hessian block structure, dependency structure, etc.

# Fields
$(FIELDS)
"""

@enumx Ordering begin
    unknown
    stages
    collections
end

abstract type AbstractLayout end
mutable struct Layout{B} <: AbstractLayout
    blocks::B
    ax::ComponentArrays.AbstractAxis
    permutation::AbstractVector
    ordering::Ordering.T
    
    function Layout(blocks::B, ax::A; permutation::P = nothing, ordering = Ordering.unknown) where {B, A <: ComponentArrays.AbstractAxis, P <: Union{AbstractVector, Nothing}}        
        if isnothing(permutation)
            permutation = UnitRange{Int64}(1, axlength(ax))
        else
            @assert isperm(permutation)
            if permutation == UnitRange{Int64}(1, axlength(ax))
                permutation = UnitRange{Int64}(1, axlength(ax))
            end
        end
        layout = new{typeof(blocks)}(blocks, ax, permutation, ordering)
        
        #All blocks should either be variable blocks or constraint blocks
        btypes = blocks .|> blocktypeof |> collect |> unique!
        ltype = btypes[1] <: Variables ? Variables : Constraints
        @assert all(btypes .|> x -> x <: ltype)
        
        btypes .|> bt -> assert_Layout(bt, layout)
        blocks .|> blk -> assert_Layout(blk, layout)
        return layout
    end
end

function Layout(layoutVec::LayoutVec; ordering::Ordering.T = Ordering.unknown)
    return Layout(get_blockDescriptors(layoutVec), to_Axis(layoutVec), permutation = to_Vector(layoutVec), ordering = ordering)
end

function Base.show(io::IO, ::MIME"text/plain", layout::Layout)
    tags = [blk.tag for blk in layout.blocks]
    print(io, "Layout with blocks tagged ", tags, "\npermutation ", layout.permutation, "\nordering ", layout.ordering)
end
Base.show(io::IO, layout::Layout) = Base.show(io, MIME"text/plain"(), layout)


struct NLPlayout <: AbstractLayout
    vLayout::Layout
    cLayout::Layout
    function NLPlayout(vLayout::Layout, cLayout::Layout)
        layout = new(vLayout, cLayout)
        layout.vLayout.blocks .|> blk -> assert_Layout(blk, layout)
        layout.cLayout.blocks .|> blk -> assert_Layout(blk, layout)
        return layout
    end
end

function Base.show(io::IO, M::MIME"text/plain", layout::NLPlayout)
    print(io, "NLPlayout(vLayout = ")
    Base.show(io, M, layout.vLayout)
    print(io, ",\ncLayout = ")
    Base.show(io, M, layout.cLayout)
    print(")")
end
Base.show(io::IO, layout::NLPlayout) = Base.show(io, MIME"text/plain"(), layout)

# function NLPlayout(vblocks::VB, vax::VA, vperm::VP, cblocks::CB, cax::CA, cperm::CP; var_ordering = Orderings.unknown, con_ordering = Orderings.unknown) where {VB, VA <: ComponentArrays.AbstractAxis, VP <: AbstractVector, CB, CA <: ComponentArrays.AbstractAxis, CP <: AbstractVector}
#     vLayout = Layout(vblocks, vax, vperm; ordering = var_ordering)
#     cLayout = Layout(cblocks, cax, cperm; ordering = con_ordering)
#     return NLPlayout(vLayout, cLayout)
# end
# function NLPlayout(vblocks::VB, vax::VA, vperm::VP, cLayout::Layout; var_ordering = Orderings.unknown) where {VB, VA <: ComponentArrays.AbstractAxis, VP <: AbstractVector}
#     vLayout = Layout(vblocks::VB, vax::VA, vperm::VP; ordering = var_ordering)
#     return NLPlayout(vLayout, cLayout)
# end
# function NLPlayout(vLayout, cblocks::CB, cax::CA, cperm::CP; con_ordering = Orderings.unknown) where {CB, CA <: ComponentArrays.AbstractAxis, CP <: AbstractVector}
#     cLayout = Layout(cblocks, cax, cperm; ordering = con_ordering)
#     return NLPlayout(vLayout, cLayout)
# end




"""
    Methods for specific block types should provide sanity checks for the 
    layout the BlockDescriptor is embedded in. E.g. a multiple shooting variable
    block should have free and dependent (indirect) subblocks.
"""
function assert_Layout(::BlockDescriptor{B}, ::Layout) where B <: Block end

"""
    Methods for specific block types should provide sanity checks for all
    BlockDescriptors of that type in the layout, e.g. Hessian blocks 
    must cover the full range.
"""
function assert_Layout(::Type{B}, ::Layout) where B <: Block end

"""
    Method for specific block types should provide sanity checks for all
    associated layouts the BlockDescriptor references or is embedded in.
    E.g. a multiple shooting variable block should reference an associated
    constraint block of Matchings.
"""
function assert_Layout(::BlockDescriptor{B}, ::NLPlayout) where B <: Block end


tagmap(layout::Layout) = Dict((BD.tag => BD) for BD in layout.blocks)

subkeys(@nospecialize(blk::BlockDescriptor), layout::Layout) = subkeys(blk, layout.ax)
subrange(@nospecialize(blk::BlockDescriptor), layout::Layout) = subrange(blk, layout.ax)
sublength(@nospecialize(blk::BlockDescriptor), layout::Layout) = sublength(blk, layout.ax)

function blocks_of_type(::Type{T}, layout::Layout) where T <: Block
    return layout.blocks |> Base.Fix{1}(filter, blk -> blocktypeof(blk) <: T) |> collect
end

function sort_blocks!(arr::AbstractVector{T}, layout::Layout) where T <: BlockDescriptor
    return sort!(arr, by = (blk -> first(subrange(blk, layout))))
end

"""Extract blocks that have no subblocks and return them sorted"""
function simple_blocks(layout::Layout)
    layout.blocks |> Base.Fix{1}(filter, x -> (typeof(layout.ax[x].ax) <: Shaped1DAxis)) |> collect |> Base.Fix{2}(sort_blocks!, layout) #|> (arr -> sort(arr, by = (blk -> first(subrange(blk, layout.ax)))))
end

function subblocks(@nospecialize(blk::BlockDescriptor), layout::Layout)
    let __MP = tagmap(layout)
        blk in layout.blocks && return subkeys(blk, layout) .|> tag ->__MP[tag]
    end
    error("Block is not part of the given Layout")
end

function first_subblock(@nospecialize(blk::BlockDescriptor), layout::Layout)
    let __MP = tagmap(layout)
        blk in layout.blocks && return __MP[first(subkeys(blk, layout)).tag]
    end
    error("Block is not part of the given Layout")
end