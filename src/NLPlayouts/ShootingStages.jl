"""
    System of NLP variables resulting from a multiple shooting,
    with the variables being ordered as DF [Dependent,Free] in each
    shooting interval. All direct children must be of blocktype Hess,
    and have subblocks indicating dependent and free sections.
    
    ShootingStages
    |...Hess
        |...Free
    |...Hess
        |...Dependent
        |...Free
    |...Hess
     .
     .
     .
    |...Hess
        |...Dependent
        |...Free
    
    The dependent and free sections may have further sublayouts, marking
    e.g. controls and parameters.
    In addition, it must have an attribute :matchings referring to a 
    Matchings constraint block. Its k-th child matches the dependent
    variables of interval k+1 to the previous interval.
"""
abstract type ShootingStages <: Variables end

abstract type Free <: Variables end
"""Variables matched at the start of a shooting interval or problem stage."""
abstract type Dependent <: Variables end


function BlockDescriptor{arg_T}(; kwargs...) where arg_T <: ShootingStages
    @assert :matchings in keys(kwargs) && blocktypeof(kwargs[:matchings]) <: Matchings
    return BlockDescriptor{Btype{ShootingStages}}(; kwargs...)
end


function assert_Layout(BD::BlockDescriptor{B}, layout::NLPlayout) where B <: ShootingStages
    #a) Direct subblocks must be Hessian blocks
    Hchildren = subblocks(BD, layout.vLayout)
    @assert all(isa.(blocktypeof.(Hchildren), Type{Hess})) "All direct subblocks of ShootingStages must have BlockType \"Hess\""
    
    #b) One matching block for each shooting stage
    MTC = BD.attr[:matchings]
    Mchildren = subblocks(MTC, layout.cLayout)
    @assert (length(Mchildren) == length(Hchildren) - 1) "Number matching conditions does not match number of shooting stages"
    
    #c) Hessian blocks except the first and the last must have a Free and a Dependent subblock
    #d) The size of the n-th matching subblock must match the size of the n-th dependent subblock
    for i in eachindex(Hchildren)[2:end-1]
        DFchildren = subblocks(Hchildren[i], layout.vLayout)
        @assert (length(DFchildren) == 2 && blocktypeof(first(DFchildren)) == Dependent && blocktypeof(last(DFchildren)) == Free) "Every Hessian block of a ShootingStages except the first and last must have exactly two subblocks (Free and Dependent)"
        @assert (length(subrange(first(DFchildren), layout.vLayout)) == length(subrange(Mchildren[i-1], layout.cLayout))) "Output dimension of matching $(i-1) does not match size of associated dependent variable block (block $i)"
    end
    
    #e) Last Hessian block may have one Dependent or one Dependent and one Free subblock.
    i = lastindex(Hchildren)
    DFchildren = subblocks(Hchildren[i], layout.vLayout)
    @assert (1 <= length(DFchildren) <= 2 && blocktypeof(first(DFchildren)) == Dependent && (length(DFchildren) == 1 || blocktypeof(last(DFchildren)) == Free)) "Every Hessian block of a ShootingStages except the first and last must have exactly two subblocks (Free and Dependent)"
    @assert (length(subrange(first(DFchildren), layout.vLayout)) == length(subrange(Mchildren[i-1], layout.cLayout))) "Output dimension of matching $(i-1) does not match size of associated dependent variable block (block $i)"
    
    return nothing
end

