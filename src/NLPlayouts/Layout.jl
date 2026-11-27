"""
$(TYPEDEF)
A generic type to store structure information of a nonlinear program,
e.g. Hessian block structure, dependency structure, etc.

# Fields
$(FIELDS)
"""
# struct NLPlayout{VB, VL <: ComponentArrays.AbstractAxis, CB, CL <: ComponentArrays.AbstractAxis}
#     "Collection of BlockDescriptor{Variables} describing blocks of variables"
#     vBlocks::VB
#     "A mapping of the BlockDescriptors to sections of the variables"
#     vLayout::VL
#     # "The permutation required to sort variables/constraints according to the above layout"
#     # permutation::P where {P <: AbstractVector}
    
#     "Collection of all BlockDescriptor{Constraints} describing blocks of constraints"
#     cBlocks::CB
#     "See vLayout"
#     cLayout::CL
    
#     function NLPlayout(vB::VB, vL::VL, cB::CB, cL::CL) where {VB, VL <: ComponentArrays.AbstractAxis, CB, CL <: ComponentArrays.AbstractAxis}
#         layout = new{VB, VL, CB, CL}(vB, vL, cB, cL)
#         for vBlock in layout.vBlocks
#             assert_Layout(vBlock, layout)
#         end
        
#         #If Hess-blocks are present, they must cover the full range exactly.
#         hBlocks = hessBlocks(layout)
#         hlength = sum(hBlocks .|> Base.Fix1(axsubrange, layout.vLayout) .|> length)
#         @assert hlength in (0, axlength(layout.vLayout))
        
#         return layout
#     end
# end

@enumx Ordering begin
    unknown
    stages
    collections
end

abstract type AbstractLayout end
mutable struct Layout{B, A <: ComponentArrays.AbstractAxis} <: AbstractLayout
    blocks::B
    ax::A
    permutation::AbstractVector
    ordering::Ordering.T
    
    function Layout(blocks::B, ax::A; permutation::P = nothing, ordering = Ordering.unknown) where {B, A <: ComponentArrays.AbstractAxis, P <: Union{AbstractVector, Nothing}}        
        if isnothing(permutation)
            permutation = UnitRange{Int64}(1, axlength(ax))
        else
            @assert isperm(permutation)
        end
        layout = new{typeof(blocks), typeof(ax)}(blocks, ax, permutation, ordering)
        
        #All blocks should either be variable blocks or constraint blocks
        btypes = blocks .|> blocktypeof |> collect |> unique!
        ltype = btypes[1] <: Variables ? Variables : Constraints
        @assert all(btypes .|> x -> x <: ltype)
        
        btypes .|> bt -> assert_Layout(bt, layout)
        blocks .|> blk -> assert_Layout(blk, layout)
        return layout
    end
end

function Layout(prelayout::AbstractVector{TupleBD}; permutation::Union{AbstractVector{T}, Nothing} = nothing, ordering::Ordering.T = Ordering.unknown) where {T <: Integer}
    ax = to_Axis(prelayout)
    return Layout(get_BlockDescriptors(prelayout), to_Axis(prelayout), permutation, ordering = ordering)
end

function Base.show(io::IO, ::MIME"text/plain", layout::Layout)
    print(io, "Layout with blocks ", blocks, ", permutation ", permutation, ", ordering ", ordering)
end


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

function Base.show(io::IO, ::MIME"text/plain", layout::NLPlayout)
    vtags = [blk.tag for blk in layout.vBlocks]
    ctags = [blk.tag for blk in layout.cBlocks]
    print(io, "NLPlayout with vBlocks ", vtags, " and ctags ", ctags)
end

Base.show(io::IO, layout::NLPlayout) = Base.show(io, MIME"text/plain"(), B)
