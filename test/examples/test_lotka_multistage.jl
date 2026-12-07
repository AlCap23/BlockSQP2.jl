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
    @test maximum(abs, residuals) ≤ 1.0e-12
    solution = solve_lotka_multistage(model)
    @test successful_retcode(solution)
    @test solution.objective ≈ 1.5337534 atol = 2.0e-6
    @test solution.objective < problem.f(problem.u0, problem.p)
    problem.f.cons(residuals, solution.u, problem.p)
    @test maximum(abs, residuals) ≤ 1.0e-6
    controls = [solution.u[indices] for indices in control_indices]
    @test all(control -> -1.0e-8 ≤ only(control) ≤ 1 + 1.0e-8, controls)

    # Replay the optimized controls without lifted states to independently
    # check continuity, the population introduced at the transition, and cost.
    state = [0.5, 0.7]
    cost = 0.0
    for (i, control) in enumerate(controls)
        state, increment = lotka_multistage_interval(state, control, 12 / (intervals * substeps), substeps)
        cost += increment
        i == intervals && (state = lotka_multistage_transition(state))
    end
    @test cost ≈ solution.objective atol = 2.0e-6

    global_target = only(last(BlockSQP2.create_condenser_args(layout)))
    subsystem_targets = last(BlockSQP2.create_condenser_args(layout; split_policy = :subsystems))
    @test (global_target.cblock_start, global_target.cblock_end) == (0, 2intervals - 1)
    @test [(t.cblock_start, t.cblock_end) for t in subsystem_targets] ==
        [(0, intervals - 1), (intervals, 2intervals - 1)]
    full = BlockSQP2.Condenser(layout)
    globally_split = BlockSQP2.PartialCondenser(layout, 3)
    subsystem_split = BlockSQP2.PartialCondenser(layout, 2; split_policy = :subsystems)
    @test BlockSQP2.condensed_nBlocks(full) == 1
    @test BlockSQP2.condensed_nBlocks(globally_split) == 3
    @test BlockSQP2.condensed_nBlocks(subsystem_split) == 4
    @test_throws ArgumentError BlockSQP2.PartialCondenser(layout, 2; split_policy = :invalid)
    for kwargs in ((; condenser = full), (; N_pcond = 3), (; N_pcond = 2, split_policy = :subsystems))
        condensed = solve_lotka_multistage(model; sparse = true, layout, kwargs...)
        @test successful_retcode(condensed)
        @test condensed.objective ≈ solution.objective atol = 2.0e-6
        problem.f.cons(residuals, condensed.u, problem.p)
        @test maximum(abs, residuals) ≤ 1.0e-6
    end
end
