"""BlockDescriptor type for describing a system of variables with a sequence
of subsystems describing problem stages that are connected via stage matching
conditions. All direct children must be of blocktype Hess (e.g. a system of
variables arising from a single shooting parameterization), ShootingStages 
(system of variables arising from a multiple shooting parameterization) or
MultiStage. 

It must have an attribute "matchings" referring to a constraint block of 
blocktype MultiStageMatchings. Its children follow stage order, with a
MultiStageMatching before each stage after the first and the matching group
of each ShootingStages or nested MultiStage child in its corresponding position."""
abstract type MultiStage <: Variables end
function BlockDescriptor{arg_T}(; kwargs...) where arg_T <: MultiStage
    @assert :matchings in keys(kwargs) && blocktypeof(kwargs[:matchings]) <: MultiStageMatchings
    return BlockDescriptor{Btype{arg_T}}(; kwargs...)
end

"""BlockDescriptor type for describing a section of constraints
that matches two (multiple) shooting systems in a multistage problem."""
abstract type MultiStageMatching <: Constraints end

"""BlockDescriptor type for describing a section of constraints
that orders within-stage matching groups and between-stage matching blocks."""
abstract type MultiStageMatchings <: Constraints end
function assert_Layout(blk::BlockDescriptor{B}, layout::Layout) where B <: MultiStageMatchings
    subtypes = [blocktypeof(subblk) for subblk in subblocks(blk, layout)]
    follows_stage = false
    for sub in subtypes
        if follows_stage
            @assert sub <: MultiStageMatching "Matchings/MultiStageMatchings must be followed by a MultiStageMatching"
            follows_stage = false
        else
            @assert sub <: Union{MultiStageMatching, Matchings, MultiStageMatchings} "MultiStageMatchings has invalid subblock"
            follows_stage = sub <: Union{Matchings, MultiStageMatchings}
        end
    end
end


function assert_Layout(BD::BlockDescriptor{B}, layout::NLPlayout) where {B <: MultiStage}
    variables, constraints = layout.vLayout, layout.cLayout
    stages = subblocks(BD, variables)
    @assert !isempty(stages) "MultiStage requires at least one stage"
    ordered_matches = subblocks(BD.attr[:matchings], constraints)
    next_match = 1
    for (i, stage) in enumerate(stages)
        @assert blocktypeof(stage) <: Union{ShootingStages, Hess, MultiStage} "Invalid MultiStage child"
        if i > 1
            @assert next_match <= length(ordered_matches) "Missing stage matching before stage $i"
            matching = ordered_matches[next_match]
            @assert blocktypeof(matching) <: MultiStageMatching "Expected a stage matching before stage $i"
            hessian = stage
            while blocktypeof(hessian) <: Union{ShootingStages, MultiStage}
                hessian = first_subblock(hessian, variables)
            end
            @assert blocktypeof(hessian) <: Hess "Expected an initial Hessian block for stage $i"
            sections = subblocks(hessian, variables)
            @assert !isempty(sections) && blocktypeof(first(sections)) <: Dependent "Stage $i must start with dependent variables"
            @assert sublength(first(sections), variables) == sublength(matching, constraints) "Stage matching dimension does not match the initial dependent variables of stage $i"
            next_match += 1
        end
        if blocktypeof(stage) <: Union{ShootingStages, MultiStage}
            @assert next_match <= length(ordered_matches) && ordered_matches[next_match] == stage.attr[:matchings] "Expected the matching group of stage $i"
            next_match += 1
        end
    end
    @assert next_match == length(ordered_matches) + 1 "Extra blocks in MultiStageMatchings"
    return nothing
end
