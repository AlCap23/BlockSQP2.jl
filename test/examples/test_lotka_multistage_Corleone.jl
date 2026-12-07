using LinearAlgebra: I
using Test
using Optimization.SciMLBase: successful_retcode

include("../../examples/lotka_multistage_Corleone.jl")

@testset "Two- and three-species fishery with Corleone" begin
    intervals = 20
    example = lotka_multistage_corleone_problem(; intervals)
    (; problem, layout, model) = example
    @test hessBlockSizes(layout) == vcat(1, fill(4, intervals - 1), fill(5, intervals))
    @test axlength(layout.cLayout.ax) == 7intervals - 3
    link = only(blocks_of_type(nlpMultiStageMatching, layout.cLayout))
    link_rows = layout.cLayout.permutation[subrange(link, layout.cLayout)]
    @test link_rows == (7(intervals - 1) + 1):(7(intervals - 1) + 4)
    @test layout.vLayout.permutation != eachindex(problem.u0)
    @test layout.cLayout.permutation != eachindex(problem.lcons)

    _, reconstruct = pack(default_vectorizer(), model.ps)
    residuals(x) = optimization_constraints(model, reconstruct(x))
    jacobian = ForwardDiff.jacobian(residuals, problem.u0)
    pattern = copy(problem.f.cons_jac_prototype)
    fill!(nonzeros(pattern), 1.0)
    @test maximum(abs, jacobian[iszero.(Matrix(pattern))]) ≤ 1.0e-12
    first_phase_width = 1 + 4(intervals - 1)
    incoming = layout.vLayout.permutation[(first_phase_width + 1):(first_phase_width + 4)]
    @test jacobian[link_rows, incoming] ≈ I

    reference = solve_lotka_multistage_corleone(example; options = BlockSQP2.Options(sparse = false, print_level = 0))
    @test successful_retcode(reference)
    @test reference.objective ≈ 1.5337534 atol = 5.0e-5
    @test maximum(abs, residuals(reference.u)) ≤ 2.0e-6
    full = BlockSQP2.Condenser(layout)
    for kwargs in ((; condenser = full), (; N_pcond = 3), (; N_pcond = 2, split_policy = :subsystems))
        condensed = solve_lotka_multistage_corleone(example; kwargs...)
        @test successful_retcode(condensed)
        @test condensed.objective ≈ reference.objective atol = 2.0e-6
        @test maximum(abs, residuals(condensed.u)) ≤ 2.0e-6
    end
end

@testset "Lotka fishery with a direct Corleone transition" begin
    intervals = 20
    initial = [0.5, 0.7]
    phase1 = lotka_corleone_phase(vcat(initial, 0.0), intervals)
    phase2 = lotka_corleone_phase(vcat(lotka_multistage_transition(initial), 0.0), intervals)
    transition = StageTransition(
        (traj, _) -> begin
            xf = last(traj.u)
            return vcat(lotka_multistage_transition(xf), last(xf))
        end
    )
    model = CorleoneDynamicOptProblem(Stages(phase1, transition, phase2), :u₄)
    layout = get_layout(model)
    @test hessBlockSizes(layout) == vcat(1, fill(4, intervals - 2), fill(5, intervals))
    @test isempty(blocks_of_type(nlpMultiStage, layout.vLayout))
    @test length(blocks_of_type(nlpMatching, layout.cLayout)) == 2intervals - 2
    prototype = lotka_corleone_matching_prototype(layout)
    problem = OptimizationProblem(model, AutoForwardDiff(); function_kwargs = (; cons_jac_prototype = prototype))
    solution = solve_lotka_multistage_corleone((; problem, layout); condenser = BlockSQP2.Condenser(layout))
    @test successful_retcode(solution)
    @test solution.objective ≈ 1.5337534 atol = 5.0e-5
    _, reconstruct = pack(default_vectorizer(), model.ps)
    @test maximum(abs, optimization_constraints(model, reconstruct(solution.u))) ≤ 2.0e-6
end
