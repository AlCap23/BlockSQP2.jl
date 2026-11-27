function _to_NamedTuple(arg::Integer, start::Ref{I}) where I <: Integer
    return UnitRange(start[], (start[] += I(arg)) - I(1))
end
function _to_NamedTuple(arg::UnitRange, start::Ref{I}) where I <: Integer
    i = start[]
    start[] += length(arg)
    return arg .- I(first(arg)) .+ i
end
function _to_NamedTuple(arg::Vector{Tuple{BD, T}}, start::Ref{I}) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}, I <: Integer}
    return to_NamedTuple(arg, start)
end

function to_NamedTuple(arg::Vector{Tuple{BD, T}}, start::Ref{I} = Ref{Int64}(1)) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}, I <: Integer}
    vals = Union{NamedTuple, UnitRange}[]
    for elem in arg
        push!(vals, _to_NamedTuple(last(elem), start))
    end
    return NamedTuple{(_tags(arg)...,)}((vals...,))
end


function to_ComponentArray(arg::Vector{Tuple{BD, T}}) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}}
    return arg |> to_NamedTuple |> ComponentArray
end


function to_Vector(arg::Integer)
    error("Cannot convert Integer in Vector{Tuple{<:AbstractBlockDescriptor,<:Union{AbstractVector, Integer}}} to Vector")
end
to_Vector(arg::AbstractVector) = collect(arg)
function to_Vector(arg::Vector{Tuple{BD, T}}) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}}
    arg .|> last .|> to_Vector |> Base.splat(vcat)
end


_to_UR!(arg::Integer, start::Ref{I} = Ref{Int64}(1)) where {I <: Integer} = 
    UnitRange(start[], (start[] += I(arg)) - I(1))
_to_UR!(arg::UnitRange, start::Ref{I} = Ref{Int64}(1)) where {I <: Integer} = 
    UnitRange(start[], (start[] += I(length(arg))) - I(1))
function _to_UR!(arg::Vector{Tuple{BD, T}}, start::Ref{I} = Ref{Int64}(1)) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}, I <: Integer}
    ret = Tuple{B, AbstractVector}[]
    for elem in arg
        push!(ret, (first(elem), _to_UR!(last(elem), start)))
    end
    return ret
end

to_UR(arg::Vector{Tuple{BD, T}}, start::Integer = 1) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}} = 
    _to_UR!(arg, Ref(start))


axlength(arg::ComponentArrays.Axis) = sum([length(arg[key]) for key in keys(arg)])


function to_ViewAxis(arg::UnitRange, start::Ref{I}) where I <: Integer
    i = start[]
    start[] += length(arg)
    return arg .- I(first(arg)) .+ i 
end
function to_ViewAxis(arg::Integer, start::Ref{I}) where {I <: Integer}
    return UnitRange(start[], (start[] += I(arg)) - I(1))
end
function to_ViewAxis(arg::AbstractVector, start::Ref{I}) where I <: Integer
    ax = to_Axis(arg)
    return ViewAxis(UnitRange(start[], (start[] += I(axlength(ax))) - I(1)), ax)
end

function to_Axis(arg::Vector{Tuple{BD, T}}) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}}
    names = Symbol[]
    vals = Union{UnitRange,ViewAxis}[]
    start = Ref(1)
    for elem in arg
        push!(vals, to_ViewAxis(last(elem), start))
    end
    return Axis(NamedTuple{(_tags(arg)...,)}((vals...,)))
end


function blockDescriptors(arg::T) where {T <: Union{Integer, UnitRange}}
    return BlockDescriptor[]
end
function blockDescriptors(arg::Tuple{BD, T}) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}}
    return vcat([first(arg)], blockDescriptors(last(arg)))
end
function blockDescriptors(arg::AbstractVector{Tuple{BD, T}}) where {BD <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}}
    return arg .|> blockDescriptors |> splat(vcat)
end


function Base.getindex(collection::ComponentArray, @nospecialize(ind::BlockDescriptor))
    return !isnothing(ind.parent) ? collection[ind.parent][ind.tag] : collection[ind.tag]
end

function Base.getindex(ax::AbstractAxis, @nospecialize(ind::BlockDescriptor))
    return !isnothing(ind.parent) ? ax[ind.parent].ax[ind.tag] : ax[ind.tag]
end

function Base.view(collection::ComponentArray, @nospecialize(ind::BlockDescriptor))
    return !isnothing(ind.parent) ? view(view(collection, ind.parent), ind.tag) : view(collection, ind.tag)
end


function subkeys(@nospecialize(blk::BlockDescriptor), ax::AbstractAxis)
    return ax[blk].ax |> keys |> collect
end
function subrange(@nospecialize(blk::BlockDescriptor), ax::AbstractAxis)
    return !isnothing(blk.parent) ? subrange(blk.parent, ax)[ax[blk].idx] : ax[blk].idx
end
function sublength(@nospecialize(blk::BlockDescriptor), ax::AbstractAxis)
    return length(ax[blk].idx)
end
subkeys(@nospecialize(blk::BlockDescriptor), layout::Layout) = subkeys(blk, layout.ax)
subrange(@nospecialize(blk::BlockDescriptor), layout::Layout) = subrange(blk, layout.ax)
sublength(@nospecialize(blk::BlockDescriptor), layout::Layout) = sublength(blk, layout.ax)

"""Extract blocks that have no subblocks"""
function simple_blocks(layout::Layout)
    layout.blocks |> Base.Fix{1}(filter, x -> (typeof(layout.ax[x].ax) <: Shaped1DAxis)) |> collect |> (arr -> sort(arr, by = (blk -> first(subrange(blk, layout.ax)))))
end


function has_parent(@nospecialize(b::BlockDescriptor), @nospecialize(p::BlockDescriptor))
    return !isnothing(b.parent) && (b.parent == p || has_parent(b.parent, p))
end

"""
Check whether the BlockDescriptor or any of its parents are of a certain block type.
"""
function has_parent_type(@nospecialize(blk::BlockDescriptor), TP::Type{T}) where T <: Block
    return blocktypeof(blk) isa Type{T} || (!isnothing(blk.parent) && has_parent_type(blk.parent, TP))
end

function has_parent_subtype(@nospecialize(blk::BlockDescriptor), TP::Type{T}) where T <: Block
    return blocktypeof(blk) <: T || (!isnothing(blk.parent) && has_parent_subtype(blk.parent, TP))
end


function blocks_of_type(::Type{T}, layout::Layout) where T <: Block
    return layout.blocks |> Base.Fix{1}(filter, blk -> blocktypeof(blk) <: T) |> collect
end

function sort_blocks!(arr::AbstractVector{T}, layout::Layout) where T <: BlockDescriptor
    return sort!(arr, by = (blk -> first(subrange(blk, layout))))
end


function subblocks(@nospecialize(blk::BlockDescriptor), layout::Layout)
    let __MP = tagmap(layout)
        blk in layout.blocks && return subkeys(blk, layout) .|> tag ->__MP[tag]
    end
    error("Block is not part of the given Layout")
end