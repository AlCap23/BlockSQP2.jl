using BlockSQP2
using BlockSQP2.NLPlayouts: get_layout
using ComponentArrays, Corleone, LuxCore
using Optimization, OrdinaryDiffEqTsit5, Random
import DifferentiationInterface, ForwardDiff, SparseMatrixColorings

function lotka_corleone_dynamics(u, p, t)
    return [
        u[1] - p[2] * prod(u[1:2]) - 0.4 * p[1] * u[1],
        -u[2] + p[3] * prod(u[1:2]) - 0.2 * p[1] * u[2],
        (u[1] - 1.0)^2 + (u[2] - 1.0)^2,
    ]
end

function lotka_corleone_problem()
    ode = ODEProblem(lotka_corleone_dynamics, [0.5, 0.7, 0.0], (0.0, 12.0), [1.0, 1.0, 1.0])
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
    return (; prob, layout, model, ps)
end

if abspath(PROGRAM_FILE) == @__FILE__
    (; prob, layout) = lotka_corleone_problem()
    solution = solve(prob, BlockSQP2.Optimizer(); layout, N_pcond = 4, maxiters = 300, opt_tol = 1.0e-5)
    println("Return code = ", solution.retcode, ", objective = ", solution.objective)
end
