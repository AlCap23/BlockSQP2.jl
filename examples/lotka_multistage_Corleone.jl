using ComponentArrays, Corleone, LuxCore
using OrdinaryDiffEqTsit5, Random

# Share the dynamics, running cost, and population jump with the RK4 example.
include("example_lotka_multistage.jl")

function lotka_corleone_phase(initial, intervals)
    function dynamics(u, p, _)
        population = u[1:(end - 1)]
        return vcat(lotka_multistage_rhs(population, p), lotka_multistage_cost(population))
    end
    n = length(initial)
    ode = ODEProblem(dynamics, initial, (0.0, 12.0), [0.0]; abstol = 1.0e-10, reltol = 1.0e-9)
    grid = collect(range(0.0, 12.0; length = intervals + 1))[2:(end - 1)]
    return ShootingLayer(
        ode, Tsit5(),
        Tunable(collect(1:(n - 1)); kind = Val(:variable), lowerbound = 0.0) => grid,
        Tunable(n; kind = Val(:variable)) => grid,
        Tunable(1; kind = Val(:parameter), default = 0.0, lowerbound = 0.0, upperbound = 1.0) => grid;
        quadratures = [n], controls = [1]
    )
end

# The only constraints in this model are matchings. A row reads the preceding
# interval and its own incoming state coordinate. The pattern is expressed in
# Corleone's original packing, which the solver permutes using the layout.
function lotka_corleone_matching_prototype(layout)
    variables, constraints = layout.vLayout, layout.cLayout
    hessians = sort(blocks_of_type(nlpHess, variables); by = b -> first(subrange(b, variables)))
    matchings = simple_blocks(constraints)
    rows, columns = Int[], Int[]
    for (i, matching) in enumerate(matchings)
        before = variables.permutation[subrange(hessians[i], variables)]
        dependent = first(subblocks(hessians[i + 1], variables))
        incoming = variables.permutation[subrange(dependent, variables)]
        matching_rows = constraints.permutation[subrange(matching, constraints)]
        for (row, column) in zip(matching_rows, incoming)
            append!(rows, fill(row, length(before) + 1))
            append!(columns, before)
            push!(columns, column)
        end
    end
    return spzeros(Float64, rows, columns, length(constraints.permutation), length(variables.permutation))
end

function lotka_multistage_corleone_problem(; intervals::Integer = 20)
    intervals >= 1 || throw(ArgumentError("Each phase needs at least one shooting interval."))
    initial = [0.5, 0.7]
    phase1 = lotka_corleone_phase(vcat(initial, 0.0), intervals)
    phase2_initial = vcat(lotka_multistage_transition(initial), 0.0)
    phase2 = lotka_corleone_phase(phase2_initial, intervals)
    # Carry over both populations and the running cost, and introduce species 3.
    linkage = StageLinkage(
        (xf, _) -> vcat(lotka_multistage_transition(xf), last(xf));
        u0 = phase2_initial, bounds_u0 = ([0.0, 0.0, 0.0, -Inf], fill(Inf, 4))
    )
    stages = Stages(phase1, linkage, phase2)
    model = CorleoneDynamicOptProblem(stages, :u₄; rng = MersenneTwister(42))
    layout = get_layout(model)
    prototype = lotka_corleone_matching_prototype(layout)
    problem = OptimizationProblem(model, AutoForwardDiff(); function_kwargs = (; cons_jac_prototype = prototype))
    return (; problem, layout, model)
end

function solve_lotka_multistage_corleone(example; options = BlockSQP2.Options(print_level = 0), kwargs...)
    return solve(
        example.problem, BlockSQP2.Optimizer();
        layout = example.layout, options, maxiters = 300, opt_tol = 1.0e-6, kwargs...
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    example = lotka_multistage_corleone_problem()
    solution = solve_lotka_multistage_corleone(example; condenser = BlockSQP2.Condenser(example.layout))
    println("Return code = ", solution.retcode, ", objective = ", solution.objective)
end
