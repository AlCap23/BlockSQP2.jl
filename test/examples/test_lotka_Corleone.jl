using Corleone
using OrdinaryDiffEqTsit5
using SciMLSensitivity
using ComponentArrays
using LuxCore
using Random

using Optimization
using OptimizationMOI
using SparseArrays

using Test

function lotka_dynamics(u, p, t)
    return [
        u[1] - p[2] * prod(u[1:2]) - 0.4 * p[1] * u[1];
        -u[2] + p[3] * prod(u[1:2]) - 0.2 * p[1] * u[2];
        (u[1] - 1.0)^2 + (u[2] - 1.0)^2
    ]
end

tspan = (0.0, 12.0)
u0 = [0.5, 0.7, 0.0]
p0 = [0.0, 1.0, 1.0]

lotka_dynamics(u0, p0, tspan[1])

prob = ODEProblem(lotka_dynamics, u0, tspan, p0)

N_stages = 40
N_controls = 120

control = ControlParameter(
    range(0.0, 12.0, N_controls + 1), name = :fishing, bounds = (0.0, 1.0)
)

shooting_points = [range(0.0, 12.0, N_stages + 1)...]
mslayer = MultipleShootingLayer(
    prob, Tsit5(), shooting_points...; controls = (1 => control,),
    bounds_p = ([1.0, 1.0], [1.0, 1.0]),
    quadrature_indices = 3:3
)

msps, msst = LuxCore.setup(Random.default_rng(), mslayer)
msp = ComponentArray(msps)
ms_lb, ms_ub = Corleone.get_bounds(mslayer) .|> ComponentArray

function stage_set_all!(MSCARR::ComponentArray, inner_ind, val)
    for interval in keys(MSCARR)
        view(MSCARR, interval)[inner_ind] .= val[1:length(view(MSCARR, interval)[inner_ind])]
    end
    return
end
stage_set_all!(ms_lb, :u0, [0.0, 0.0, -Inf])

msloss = let layer = mslayer, st = msst, ax = getaxes(msp)
    (p, ::Any) -> begin
        ps = ComponentArray(p, ax)
        sols, _ = layer(nothing, ps, st)
        last(sols.u)[3]
    end
end
opt_f(x) = msloss(x, nothing)

shooting_constraints = let layer = mslayer, st = msst, ax = getaxes(msp)
    (res, p, ::Any) -> begin
        ps = ComponentArray(p, ax)
        sols, _ = layer(nothing, ps, st)
        Corleone.shooting_constraints!(res, sols)
    end
end

const N_match::Int64 = Corleone.get_number_of_shooting_constraints(mslayer, msps, msst)
matching_fun(p::AbstractVector{T}) where {T} = (res = Vector{T}(undef, N_match); shooting_constraints(res, p, nothing); res)

trajectory, _ = mslayer(nothing, msp, msst)
matching = Corleone.shooting_constraints!(zeros(N_match), trajectory)
blockIdx_CRL = Corleone.get_block_structure(mslayer)

# Each matching uses variables from the two adjacent shooting intervals.
prototype = let
    rows, cols = Int[], Int[]
    row = 0
    for kind in (:u0, :p, :controls), stage in 2:length(trajectory.shooting)
        stage_columns = (blockIdx_CRL[stage - 1] + 1):blockIdx_CRL[stage + 1]
        for _ in trajectory.shooting[stage][kind]
            row += 1
            append!(rows, fill(row, length(stage_columns)))
            append!(cols, stage_columns)
        end
    end
    spzeros(Float64, rows, cols, N_match, length(msp))
end

optfun = OptimizationFunction(
    msloss, AutoForwardDiff(); cons = shooting_constraints, cons_jac_prototype = prototype
)

optprob = OptimizationProblem(
    optfun, collect(msp), lb = collect(ms_lb), ub = collect(ms_ub), lcons = zero(matching), ucons = zero(matching)
)

using BlockSQP2
using BlockSQP2.NLPlayouts: get_layout, hessBlockIndexZeroBased
nlplayout = get_layout(mslayer, msps, msst)

blockIdx = hessBlockIndexZeroBased(nlplayout)
@test blockIdx == blockIdx_CRL


opts = BlockSQP2.sparse_options()
uopt_default = solve(
    optprob, BlockSQP2.Optimizer(),
    opttol = 1.0e-6,
    options = opts,
    blockIdx = blockIdx,
    maxiters = 300,
)
@test SciMLBase.successful_retcode(uopt_default)

opts.automatic_scaling = false #Have to disable for now
opts.conv_strategy = "reduced_regularization"
vblocks = create_vblocks(nlplayout)
uopt_structure = solve(
    optprob, BlockSQP2.Optimizer(),
    opttol = 1.0e-6,
    options = opts,
    blockIdx = blockIdx,
    vblocks = vblocks,
    maxiters = 300,
)
@test SciMLBase.successful_retcode(uopt_structure)

uopt_structure = solve(
    optprob, BlockSQP2.Optimizer(),
    opttol = 1.0e-6,
    options = opts,
    layout = nlplayout,
    N_pcond = 1,
    maxiters = 300,
)
@test SciMLBase.successful_retcode(uopt_structure)

uopt_structure_pcond = solve(
    optprob, BlockSQP2.Optimizer(),
    opttol = 1.0e-6,
    options = opts,
    layout = nlplayout,
    N_pcond = 4,
    maxiters = 300,
)
@test SciMLBase.successful_retcode(uopt_structure_pcond)

condenser = BlockSQP2.Condenser(nlplayout)
uopt_condensing = solve(
    optprob, BlockSQP2.Optimizer(),
    opttol = 1.0e-6,
    options = opts,
    blockIdx = blockIdx,
    vblocks = vblocks,
    condenser = condenser,
    maxiters = 300,
)
@test SciMLBase.successful_retcode(uopt_condensing)

partialCondenser = BlockSQP2.PartialCondenser(nlplayout, 4)
uopt_condensing = solve(
    optprob, BlockSQP2.Optimizer(),
    opttol = 1.0e-6,
    options = opts,
    blockIdx = blockIdx,
    vblocks = vblocks,
    condenser = partialCondenser,
    maxiters = 300,
)
@test SciMLBase.successful_retcode(uopt_condensing)


@test all(isapprox(s.objective, 1.3443364833694484; atol = 1e-5) for s in (uopt_default, uopt_structure, uopt_condensing))
@test all(isapprox(opt_f(s), 1.3443364833694484; atol = 1e-5) for s in (uopt_default, uopt_structure, uopt_condensing))