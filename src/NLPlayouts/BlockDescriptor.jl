abstract type AbstractBlockDescriptor end

"""generic BlockDescriptor type"""
abstract type Block end

"""BlockDescriptor type for describing a section of variables"""
abstract type Variables <: Block end

"""BlockDescriptor type for describing a section of constraints"""
abstract type Constraints <: Block end


"""
Wrapper type for inner BlockDescriptor constructor selection
"""
abstract type Btype{T <: Block} <: Block end

struct BlockDescriptor{T <: Block} <: AbstractBlockDescriptor
    tag::Symbol
    parent::Union{BlockDescriptor, Nothing}
    attr::Base.ImmutableDict{DataType, Any}
    
    function BlockDescriptor{arg_bT}(; tag = gensym(), parent = nothing, attr = Base.ImmutableDict{DataType, Any}(), kwargs...) where arg_bT <: Btype{arg_T} where arg_T
        for kwarg in kwargs
            attr = Base.ImmutableDict{DataType, Any}(attr, kwarg)
        end
        new{arg_T}(tag, parent, attr)
    end
end

function set_attr(B::BlockDescriptor, key::DataType, val::Any)
    return BlockDescriptor(tag = B.tag, parent = B.parent, attr = Base.ImmutableDict(B.attr, key => val))
end



"""
    Methods for specific block types should provide sanity checks for the
    flags and attributes of the BlockDescriptor.
"""
function BlockDescriptor{arg_T}(args...; kwargs...) where arg_T <: Block
    return BlockDescriptor{Btype{arg_T}}(args...; kwargs...)
end

BlockDescriptor(args...; kwargs...) = BlockDescriptor{Btype{Block}}(args...; kwargs...)


blocktypeof(::BlockDescriptor{T}) where T = T
addtag(@nospecialize(blk::BlockDescriptor), _tag::Symbol) = (blk.tags = (blk.tags...,_tag);)


_tags(arg::AbstractVector{Tuple{B, T}}) where {B <: AbstractBlockDescriptor, T} = arg .|> first .|> Base.Fix{2}(getfield, :tag)

function Base.show(io::IO, ::MIME"text/plain", B::BlockDescriptor{T}) where T <: Block
    _taketag(B::TB) where TB = B
    _taketag(B::TB) where TB <: BlockDescriptor = B.tag
    attr = NamedTuple((key, _taketag(B.attr[key])) for key in keys(B.attr))
    parent = isnothing(B.parent) ? "_" : B.parent.tag
    print(io, "BlockDescriptor{", T, "}(tag = ", B.tag, ", parent = ", parent, ", attr = ", attr, ")")
end

Base.show(io::IO, B::BlockDescriptor{T}) where T <: Block = Base.show(io, MIME"text/plain"(), B)