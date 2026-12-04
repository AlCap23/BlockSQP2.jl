using Test
using Optimization.SciMLBase: successful_retcode

include("../../examples/example_lotka_multistage.jl")

@testset "Two- and three-species fishery" begin
    intervals, substeps = 20, 6
    model = lotka_multistage_problem(; intervals, substeps)
    (; problem, layout, transition, control_indices) = model
    @test hessBlockSizes(layout) == vcat(1, fill(3, intervals - 1), fill(4, intervals))
    @test axlength(layout.cLayout.ax) == 5intervals - 2
    @test subrange(transition, layout.cLayout) == (2intervals - 1):(2intervals + 1)
    @test blocktypeof(only(blocks_of_type(nlpMultiStage, layout.vLayout))) == nlpMultiStage

    residuals = similar(problem.lcons)
    problem.f.cons(residuals, problem.u0, problem.p)
    @test maximum(abs, residuals) ≤ 1e-12
    solution = solve_lotka_multistage(model)
    @test successful_retcode(solution)
    @test solution.objective ≈ 1.5337534 atol = 2e-6
    @test solution.objective < problem.f(problem.u0, problem.p)
    problem.f.cons(residuals, solution.u, problem.p)
    @test maximum(abs, residuals) ≤ 1e-6
    controls = [solution.u[indices] for indices in control_indices]
    @test all(control -> -1e-8 ≤ only(control) ≤ 1 + 1e-8, controls)

    # Replay the optimized controls without lifted states to independently
    # check continuity, the population introduced at the transition, and cost.
    state = [0.5, 0.7]
    cost = 0.0
    for (i, control) in enumerate(controls)
        state, increment = lotka_multistage_interval(state, control, 12 / (intervals * substeps), substeps)
        cost += increment
        i == intervals && (state = lotka_multistage_transition(state))
    end
    @test cost ≈ solution.objective atol = 2e-6
end
