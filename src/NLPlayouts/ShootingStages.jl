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
    e.g. controls and parameters. The first interval has a Free section
    and may have a preceding Dependent section for a stage transition.
    Each later interval has both sections. A Free section may have size zero.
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

function dependent_hessian_section(hessian, sections)
    @assert length(sections) == 2 && blocktypeof(first(sections)) <: Dependent && blocktypeof(last(sections)) <: Free "Hessian block $(hessian.tag) must have a Dependent block followed by a Free block, which may have size zero"
    return first(sections)
end

function assert_initial_hessian(hessian, variables::Layout)
    sections = subblocks(hessian, variables)
    if length(sections) <= 1
        @assert length(sections) == 1 && blocktypeof(only(sections)) <: Free "Initial Hessian block $(hessian.tag) must have a Free section"
    else
        dependent_hessian_section(hessian, sections)
    end
    return nothing
end

function assert_dependent_hessian(hessian, matching, layout::NLPlayout)
    dependent = dependent_hessian_section(hessian, subblocks(hessian, layout.vLayout))
    @assert 0 < sublength(dependent, layout.vLayout) == sublength(matching, layout.cLayout) "Matching $(matching.tag) must have the same positive size as the Dependent block of $(hessian.tag)"
    return nothing
end


function assert_Layout(BD::BlockDescriptor{B}, layout::NLPlayout) where B <: ShootingStages
    #a) Direct subblocks must be Hessian blocks
    Hchildren = subblocks(BD, layout.vLayout)
    @assert all(isa.(blocktypeof.(Hchildren), Type{Hess})) "All direct subblocks of ShootingStages must have BlockType \"Hess\""
    
    #b) One matching block for each shooting stage
    MTC = BD.attr[:matchings]
    Mchildren = subblocks(MTC, layout.cLayout)
    @assert (length(Mchildren) == length(Hchildren) - 1) "Number matching conditions does not match number of shooting stages"
    assert_initial_hessian(first(Hchildren), layout.vLayout)
    
    for (hessian, matching) in zip(Iterators.drop(Hchildren, 1), Mchildren)
        assert_dependent_hessian(hessian, matching, layout)
    end
    
    return nothing
end

