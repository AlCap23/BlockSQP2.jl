function _to_NamedTuple(arg::Integer, start::Ref{I}) where {I <: Integer}
    return UnitRange(start[], (start[] += I(arg)) - I(1))
end
_to_NamedTuple(indices::AbstractVector{<:Integer}, start::Ref{I}) where {I <: Integer} =
    _to_NamedTuple(length(indices), start)
function _to_NamedTuple(arg::PreLayoutVec, start::Ref{I}) where {I <: Integer}
    return to_NamedTuple(arg, start)
end

function to_NamedTuple(arg::PreLayoutVec, start::Ref{I} = Ref{Int}(1)) where {I <: Integer}
    vals = Union{NamedTuple, UnitRange}[]
    for elem in arg
        push!(vals, _to_NamedTuple(last(elem), start))
    end
    return NamedTuple{(_tags(arg)...,)}((vals...,))
end


function to_ComponentArray(arg::PreLayoutVec)
    return arg |> to_NamedTuple |> ComponentArray
end


function to_Vector(arg::Integer)
    error("Cannot convert Integer in Vector{Tuple{<:AbstractBlockDescriptor,<:Union{AbstractVector, Integer}}} to Vector")
end
to_Vector(arg::AbstractVector) = collect(arg)
function to_Vector(arg::LayoutVec)
    return arg .|> last .|> to_Vector |> Base.splat(vcat)
end


_to_UR!(arg::Integer, start::Ref{I} = Ref{Int64}(1)) where {I <: Integer} =
    UnitRange(start[], (start[] += I(arg)) - I(1))
_to_UR!(arg::AbstractVector{<:Integer}, start::Ref{I} = Ref{Int64}(1)) where {I <: Integer} =
    UnitRange(start[], (start[] += I(length(arg))) - I(1))
function _to_UR!(arg::PreLayoutVec{BD, T}, start::Ref{I} = Ref{Int64}(1)) where {BD, T, I <: Integer}
    ret = Tuple{BD, AbstractVector}[]
    # ret = Tuple{AbstractBlockDescriptor, AbstractVector}[]
    for elem in arg
        push!(ret, (first(elem), _to_UR!(last(elem), start)))
    end
    return ret
end

to_UR(arg::PreLayoutVec, start::I = Int64(1)) where {I <: Integer} =
    _to_UR!(arg, Ref(start))


axlength(arg::ComponentArrays.Axis) = sum([length(arg[key]) for key in keys(arg)])


function to_ViewAxis(arg::Integer, start::Ref{I}) where {I <: Integer}
    return UnitRange(start[], (start[] += I(arg)) - I(1))
end
to_ViewAxis(indices::AbstractVector{<:Integer}, start::Ref{I}) where {I <: Integer} = to_ViewAxis(length(indices), start)
function to_ViewAxis(arg::AbstractVector, start::Ref{I}) where {I <: Integer}
    ax = to_Axis(arg)
    return ViewAxis(UnitRange(start[], (start[] += I(axlength(ax))) - I(1)), ax)
end

function to_Axis(arg::PreLayoutVec)
    names = Symbol[]
    vals = Union{UnitRange, ViewAxis}[]
    start = Ref(1)
    for elem in arg
        push!(vals, to_ViewAxis(last(elem), start))
    end
    return Axis(NamedTuple{(_tags(arg)...,)}((vals...,)))
end


function get_blockDescriptors(arg::Union{Integer, AbstractVector{<:Integer}})
    return BlockDescriptor[]
end
function get_blockDescriptors(arg::PreTupleBD)
    return vcat([first(arg)], get_blockDescriptors(last(arg)))
end
function get_blockDescriptors(arg::PreLayoutVec)
    return arg .|> get_blockDescriptors |> splat(vcat)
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


axkeys(ax::AbstractAxis) = collect(Symbol, keys(ax))
axkeys(::AbstractAxis{nothing}) = Symbol[]

function subkeys(@nospecialize(blk::BlockDescriptor), ax::AbstractAxis)
    return axkeys(ax[blk].ax)
end
function subrange(@nospecialize(blk::BlockDescriptor), ax::AbstractAxis)
    return !isnothing(blk.parent) ? subrange(blk.parent, ax)[ax[blk].idx] : ax[blk].idx
end
function sublength(@nospecialize(blk::BlockDescriptor), ax::AbstractAxis)
    return length(ax[blk].idx)
end


function has_parent(@nospecialize(b::BlockDescriptor), @nospecialize(p::BlockDescriptor))
    return !isnothing(b.parent) && (b.parent == p || has_parent(b.parent, p))
end

"""
Check whether the BlockDescriptor or any of its parents are of a certain block type.
"""
function has_parent_type(@nospecialize(blk::BlockDescriptor), TP::Type{T}) where {T <: Block}
    return blocktypeof(blk) isa Type{T} || (!isnothing(blk.parent) && has_parent_type(blk.parent, TP))
end

function has_parent_subtype(@nospecialize(blk::BlockDescriptor), TP::Type{T}) where {T <: Block}
    return blocktypeof(blk) <: T || (!isnothing(blk.parent) && has_parent_subtype(blk.parent, TP))
end
