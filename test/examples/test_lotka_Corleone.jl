using BlockSQP2.NLPlayouts: hessBlockIndexZeroBased
using Test
using Optimization.SciMLBase: successful_retcode

include("../../examples/lotka_oc_Corleone.jl")

(; prob, layout, model, ps) = lotka_corleone_problem()
@test layout.vLayout.permutation != eachindex(prob.u0)
@test layout.cLayout.permutation != eachindex(prob.lcons)
@test last(hessBlockIndexZeroBased(layout)) == length(prob.u0)

_, reconstruct = pack(default_vectorizer(), ps)
optimizer = BlockSQP2.Optimizer()
function check_solution(sol)
    @test successful_retcode(sol)
    @test sol.objective ≈ 1.3443364833694484 atol = 2.0e-5
    parameters = reconstruct(sol.u)
    @test optimization_objective(model, parameters) ≈ sol.objective atol = 1.0e-8
    return @test maximum(abs, optimization_constraints(model, parameters)) ≤ 2.0e-6
end

baseline = solve(prob, optimizer; maxiters = 300, opt_tol = 1.0e-5)
check_solution(baseline)
for N_pcond in (1, 4)
    check_solution(solve(prob, optimizer; layout, N_pcond, maxiters = 300, opt_tol = 1.0e-5))
end
condenser = BlockSQP2.Condenser(layout)
check_solution(solve(prob, optimizer; layout, condenser, maxiters = 300, opt_tol = 1.0e-5))
