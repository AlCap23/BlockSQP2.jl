using BlockSQP2
using BlockSQP2.NLPlayouts: get_layout, hessBlockIndexZeroBased
using ComponentArrays, Corleone, LuxCore
using Optimization, OrdinaryDiffEqTsit5, Random, Test
using Optimization.SciMLBase: successful_retcode
import DifferentiationInterface, ForwardDiff, SparseMatrixColorings

function lotka_dynamics(u, p, t)
    return [
        u[1] - p[2] * prod(u[1:2]) - 0.4 * p[1] * u[1],
        -u[2] + p[3] * prod(u[1:2]) - 0.2 * p[1] * u[2],
        (u[1] - 1.0)^2 + (u[2] - 1.0)^2,
    ]
end

ode = ODEProblem(lotka_dynamics, [0.5, 0.7, 0.0], (0.0, 12.0), [1.0, 1.0, 1.0])
control_grid = collect(0.1:0.1:11.9)
shooting_points = control_grid[3:3:end]
# A partial reset inside the first interval makes the constraint permutation
# nontrivial. Continuity at this reset leaves the control problem unchanged.
layer = ShootingLayer(
    ode, Tsit5(),
    Tunable(1; kind = Val(:variable), lowerbound = 0.0) => vcat(0.1, shooting_points),
    Tunable(2; kind = Val(:variable), lowerbound = 0.0) => shooting_points,
    Tunable(3; kind = Val(:variable)) => shooting_points,
    Tunable(1; kind = Val(:parameter), lowerbound = 0.0, upperbound = 1.0) => control_grid,
    Constant([2, 3]; kind = Val(:parameter)) => nothing,
)
ps, st = LuxCore.setup(MersenneTwister(42), layer)
model = CorleoneDynamicOptProblem(layer, :(u₃(12.0)); ps, st)
prob = OptimizationProblem(model, AutoForwardDiff(); sparse_constraints = true)
layout = get_layout(model)
@test layout.vLayout.permutation != eachindex(prob.u0)
@test layout.cLayout.permutation != eachindex(prob.lcons)
@test last(hessBlockIndexZeroBased(layout)) == length(prob.u0)

_, reconstruct = pack(default_vectorizer(), ps)
optimizer = BlockSQP2.Optimizer()
function check_solution(sol)
    @test successful_retcode(sol)
    @test sol.objective ≈ 1.3443364833694484 atol = 2e-5
    parameters = reconstruct(sol.u)
    @test optimization_objective(model, parameters) ≈ sol.objective atol = 1e-8
    @test maximum(abs, optimization_constraints(model, parameters)) ≤ 2e-6
end

baseline = solve(prob, optimizer; maxiters = 300, opt_tol = 1e-5)
check_solution(baseline)
for N_pcond in (1, 4)
    check_solution(solve(prob, optimizer; layout, N_pcond, maxiters = 300, opt_tol = 1e-5))
end
condenser = BlockSQP2.Condenser(layout)
check_solution(solve(prob, optimizer; layout, condenser, maxiters = 300, opt_tol = 1e-5))
