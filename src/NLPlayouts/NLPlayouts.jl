"""
    module NLPlayouts

The idea of this module is to provide a scheme to describe the variable/constraint
layout of a nonlinear program and assert assumptions on it.

To annotate a section of variables, the BlockDescriptor{BlockType} type is provided,
which has a tag::Symbol for indexing, may have a parent::BlockDescriptor and
has a Dict{Symbol, Any} of attributes (field \"attr\"). The Layout type consists
of a collection of all its BlockDescriptors, a ComponentArrays.Axis mapping them
to sections of variables/constraints and a permutation, which allows BlockDescriptors
to describe more general subsets of variables/constraints.

The intended usage is to read structure data out of the internals of a modeling 
framework (such as Corleone.jl) and expose it through the types of this module.

As nonlinear programs may be structured in various different ways (single-shooting,
multiple-shooting, multi-stage, tree, ...) and variables/constraint may have all
kinds of attributes (integer, free, dependent on free variables through matching
constraints), making it hard to capture all possible cases ahead of time.

Therefore, this module restricts itself to a selection of predefined BlockTypes,
sanity checks and utilities, without serving as a distinct modeling framework.

Sanity check utilities:
BlockDescriptor{BlockType}(; kwargs...) should check for attributes that a
BlockDescriptor of the type should have

assert_Layout(::Type{BlockType}, ::Layout) should assert assumptions about the
Layout if a certain block type is present (e.g. Hessian blocks covering the full range)
    
assert_Layout(::BlockDescriptor{BlockType}, ::Layout) should assert assumptions about
the BlockDescriptors embedding (e.g. Parameters blocks should have subblocks of BlockType
Parameter
)

assert_Layout(::BlockDescriptor{BlockType}, ::NLPlayout) should assert assumptions
concerning the interplay of the variable layout and the constraint layout.
(e.g. a dependent Block may expect a Matching to be present in the constraint layout).
"""
module NLPlayouts
using Reexport
@reexport using ComponentArrays
using DocStringExtensions
using EnumX

include("BlockDescriptor.jl")
export BlockDescriptor, blocktypeof


PreTupleBD = Tuple{B, T} where {B <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}}
PreLayoutVec = AbstractVector{Tuple{B, T}} where {B <: AbstractBlockDescriptor, T <: Union{AbstractVector, Integer}}

TupleBD = Tuple{B, V} where {B <: AbstractBlockDescriptor, V <: AbstractVector}
LayoutVec = AbstractVector{Tuple{B, V}} where {B <: AbstractBlockDescriptor, V <: AbstractVector}

export PreTupleBD, PreLayoutVec, TupleBD, LayoutVec

include("Utils.jl")
export to_NamedTuple,
       to_ComponentArray,
       to_Vector,
       to_UR, 
       axlength,
       to_Axis,
       get_blockDescriptors,
       subkeys,
       sublength,
       subrange,
       has_parent,
       has_parent_type,
       has_parent_subtype
       
include("Layout.jl")
export Layout, 
       NLPlayout, 
       tagmap, 
       assert_Layout,
       blocks_of_type,
       sort_blocks!,
       simple_blocks,
       subblocks

include("BlockTypes.jl")

export hessBlockSizes, 
       hessBlockIndexZeroBased, 
       hessBlockIndexOneBased

"""Export the given names with a prefix, 
e.g. > @prefixexport pref SomeType
     becomes
     > const prefSomeType = SomeType
     > export prefSomeType
"""
macro prefixexport(_prefix, args...)
    ret_exprs = Expr[]
    for arg in args
        push!(ret_exprs, Expr(:const, Expr(:(=), Symbol("$(_prefix)$(arg)"), Symbol("$(arg)"))))
        push!(ret_exprs, Expr(:export, Symbol("$(_prefix)$(arg)")))
    end
    return esc(Expr(:block, ret_exprs...))
end

macro nlpexport(args...)
    return esc(:(@prefixexport(nlp, $(args...))))
end

@nlpexport( Block,
            Variables,
            Constraints,
            Hess,
            Matching,
            Matchings,
            State,
            States,
            Control,
            Controls,
            Parameter,
            Parameters,
            ShootingCollections
            )


include("ShootingStages.jl")
@nlpexport ShootingStages Free Dependent

"""
    Extract structure information from objects of a modeling framework, 
    returning the variable layout and constraint layout as two TupleBD[]'s.
     
    This function requires extensions to add methods for specific frameworks.
    As these are highly specific, see the specific extension for required inputs.
"""
function get_preLayouts()
    error("No extension method available to extract layout information from the given objects")
end

"""
    Extract structure information from objects of a modeling framework,
    returning a complete NLPlayout. See `extract_preLayouts` for specifics.
    
    This function should only be used if the complete layout information
    is available from the passed arguments and does not need to be modified 
    afterwards.
"""
function get_layout(args...; kwargs...)
    prevLayout, precLayout = get_preLayouts(args...; kwargs...)
    return NLPlayout(Layout((blockDescriptors(prevLayout)...,), to_Axis(prevLayout); permutation = to_Vector(prevLayout)),
                     Layout((blockDescriptors(precLayout)...,), to_Axis(precLayout); permutation = to_Vector(precLayout))
                     )
end

export get_preLayouts, get_layout


end #module