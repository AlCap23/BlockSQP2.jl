using BlockSQP2
using BlockSQP2.NLPlayouts

const lotka_params = Dict{Symbol, Float64}(
    :c0 => 0.4,
    :c1 => 0.2,
    :t0 => 0.0,
    :t1 => 12.0
)

const lotka_vparams = Dict{Symbol, Vector{Float64}}(
    :x_init => [0.5, 0.7]
)

function lotka_rhs(x, u)
    c0, c1 = (lotka_params[x] for x in (:c0, :c1))
    return [x[1] - x[1] * x[2] - u[1] * c0 * x[1], -x[2] + x[1] * x[2] - u[1] * c1 * x[2]]
end
const lotka_nx = 2
const lotka_nu = 1

function lotka_quad(x, u)
    return [(x[1] - 1)^2 + (x[2] - 1)^2]
end

function RK4_step(rhs, quad, x0, u, DT = 1.0)
    K1, K1q = rhs(x0, u), quad(x0, u)
    K2, K2q = rhs(x0 + DT / 2 * K1, u), quad(x0 + DT / 2 * K1, u)
    K3, K3q = rhs(x0 + DT / 2 * K2, u), quad(x0 + DT / 2 * K2, u)
    K4, K4q = rhs(x0 + DT * K3, u), quad(x0 + DT * K3, u)
    x1 = x0 + DT / 6 * (K1 + 2 * K2 + 2 * K3 + K4)
    Q = DT / 6 * (K1q + 2 * K2q + 2 * K3q + K4q)
    return x1, Q
end

function RK4_M(rhs, quad, x0, u, DT = 1.0, M = 2)
    x, q = RK4_step(rhs, quad, x0, u, DT / M)
    for i in 2:M
        x, _q = RK4_step(rhs, quad, x, u, DT / M)
        q += _q
    end
    return x, q
end

function ODEsol_multi(rhs, quad, xk::AbstractArray{DTP}, uk::AbstractArray{DTP}, T = 12.0, M = 2) where {DTP <: Number}
    _N_stages = size(xk, 2)
    DT = T / _N_stages
    TMP = Vector{Tuple{Vector{DTP}, Vector{DTP}}}(undef, _N_stages)
    Threads.@threads for i in 1:_N_stages
        TMP[i] = RK4_M(rhs, quad, xk[:, i], uk[:, i], DT, M)
    end

    q_out = sum(last.(TMP))
    x_out = reduce(hcat, first.(TMP))
    return x_out, q_out
end

function ODEsol_single(rhs, quad, x0::AbstractArray{DTP}, u::AbstractArray{DTP}, T = 12.0, M = 2, arg_N = 100) where {DTP <: Number}
    DT = T / arg_N
    traj = Vector{DTP}[x0]
    Q = zeros(quad(x0, u))
    xk = x0
    for i in 1:arg_N
        xk, q = RK4_M(rhs, quad, xk, u[:, i], DT, M)
        push!(traj, xk)
        Q += q
    end
    return reduce(hcat, traj), Q
end

const N = 100
const nx = 2
const nu = 1
const nq = 1
_subscript(i::Integer) = (i |> digits |> reverse .|> dgt -> Char(0x2080 + dgt)) |> join

vPreLayout = PreTupleBD[]
cPreLayout = PreTupleBD[]

states = BlockDescriptor[]
controls = BlockDescriptor[]

matchings = BlockDescriptor{nlpMatchings}(tag = :matchings)
MSsys = BlockDescriptor{nlpShootingStages}(matchings = matchings, tag = :MSsys)

h0 = BlockDescriptor{nlpHess}(parent = MSsys, tag = :h₀)
u0 = BlockDescriptor{nlpFree}(parent = h0, tag = :u₀)

push!(vPreLayout, (h0, [(u0, nu)]))
push!(controls, u0)

c1 = BlockDescriptor{nlpMatching}(tag = :m₁, parent = matchings)
push!(cPreLayout, (c1, nx))

for i in 1:(N - 1)
    global hk = BlockDescriptor{nlpHess}(parent = MSsys, tag = Symbol(:h, _subscript(i)))
    global xk = BlockDescriptor{nlpDependent}(parent = hk, tag = Symbol(:x, _subscript(i)))
    global uk = BlockDescriptor{nlpFree}(parent = hk, tag = Symbol(:u, _subscript(i)))

    push!(vPreLayout, (hk, [(xk, nx), (uk, nu)]))

    push!(states, xk)
    push!(controls, uk)

    global ck = BlockDescriptor{nlpMatching}(parent = matchings, tag = Symbol(:m, _subscript(i + 1)))
    push!(cPreLayout, (ck, nx))
end

hN = BlockDescriptor{nlpHess}(parent = MSsys, tag = Symbol(:h, _subscript(N)))
xN = BlockDescriptor{nlpDependent}(parent = hN, tag = Symbol(:x, _subscript(N)))
uN = BlockDescriptor{nlpFree}(parent = hN, tag = Symbol(:u, _subscript(N)))

push!(vPreLayout, (hN, [(xN, nx), (uN, 0)]))
push!(states, xN)


vPreLayout = to_UR([(MSsys, vPreLayout)])
cPreLayout = to_UR([(matchings, cPreLayout)])

vAxis = to_Axis(vPreLayout)
cAxis = to_Axis(cPreLayout)
vBlocks = get_blockDescriptors(vPreLayout)
cBlocks = get_blockDescriptors(cPreLayout)

layout = NLPlayout(Layout(vPreLayout), Layout(cPreLayout))


nVar = axlength(vAxis)
lotka_MS(x, u) = ODEsol_multi(lotka_rhs, lotka_quad, x, u, lotka_params[:t1] - lotka_params[:t0], 2)
stateidx = splat(vcat)(states .|> st -> collect(subrange(st, vAxis)))
controlidx = splat(vcat)(controls .|> ctrl -> collect(subrange(ctrl, vAxis)))


function objective(arg_x)
    let _sidx = stateidx, _cidx = controlidx
        x0 = lotka_vparams[:x_init]
        x = hcat(x0, reshape(arg_x[_sidx], 2, :))
        u = reshape(arg_x[_cidx], 1, :)

        _, Q = lotka_MS(x[:, 1:(end - 1)], u)
        return first(Q)
    end
end

function shooting_constraints(arg_x)
    let _sidx = stateidx, _cidx = controlidx
        x0 = lotka_vparams[:x_init]
        x = hcat(x0, reshape(arg_x[_sidx], 2, :))
        u = reshape(arg_x[_cidx], 1, :)

        S, _ = lotka_MS(x[:, 1:(end - 1)], u)
        return collect(Iterators.flatten(x[:, 2:end] - S))
    end
end

x_init = lotka_vparams[:x_init]
x_start = ComponentArray(zeros(axlength(vAxis)), vAxis)

lb_var = ComponentArray(repeat([0.0], axlength(vAxis)), vAxis)
ub_var = ComponentArray(repeat([Inf], axlength(vAxis)), vAxis)
for state in states
    view(x_start, state)[:] = x_init
end
for control in controls
    view(ub_var, control)[:] .= 1
end

lb_con, ub_con = zeros(axlength(cAxis)), zeros(axlength(cAxis))


using ForwardDiff

f = objective
g = shooting_constraints
grad_f = x -> ForwardDiff.gradient(f, x)


using SparseConnectivityTracer
using SparseMatrixColorings
using DifferentiationInterface
using SparseArrays

sparse_forward_backend = AutoSparse(
    AutoForwardDiff();
    sparsity_detector = TracerSparsityDetector(),
    coloring_algorithm = GreedyColoringAlgorithm()
)

x_start_vec = collect(x_start)
jac_g_prep = prepare_jacobian(g, sparse_forward_backend, x_start_vec)
jac_g0 = jacobian(g, jac_g_prep, sparse_forward_backend, x_start_vec)

ROW = jac_g0.rowval .- 1
COLIND = jac_g0.colptr .- 1
jac_gNZ(x) = jacobian(g, jac_g_prep, sparse_forward_backend, x).nzval


using Optimization
using Optimization.SciMLBase
using OptimizationMOI
using Ipopt

Opt_objective(u, ::Any) = objective(u)
Opt_cons(res, u, ::Any) = (res[:] .= shooting_constraints(u))
Opt_cons_j(J, u, ::Any) = jacobian!(g, J, jac_g_prep, sparse_forward_backend, u)

Opt_f = OptimizationFunction(
    Opt_objective, AutoForwardDiff(); cons = Opt_cons, cons_j = Opt_cons_j,
    cons_jac_prototype = jac_g0
)
Opt_prob = OptimizationProblem(
    Opt_f, x_start_vec, SciMLBase.NullParameters(); lb = collect(lb_var), ub = collect(ub_var), lcons = lb_con, ucons = ub_con
)

Ipoptsol = solve(
    Opt_prob, Ipopt.Optimizer(),
    tol = 1.0e-5,
    constr_viol_tol = 1.0e-5,
    hessian_approximation = "limited-memory",
    max_iter = 300, # 165
)


# function primitive_get_vsystem(arg_layout::NLPlayout)
#     blockDs = simple_blocks(arg_layout.vLayout)

#     blockDfree = filter(blockDs) do blockD
#         blocktypeof(blockD) == nlpFree
#     end

#     blockDdep = filter(blockDs) do blockD
#         blocktypeof(blockD) == nlpDependent
#     end

#     nfree = sublength(blockDfree[1], arg_layout.vLayout)
#     ndep = sublength(blockDdep[1], arg_layout.vLayout)

#     @assert all((blockDfree .|> Base.Fix{2}(sublength, arg_layout.vLayout)) .== nfree)
#     @assert all((blockDdep .|> Base.Fix{2}(sublength, arg_layout.vLayout)) .== ndep)

#     vgroup_ind = [Int64[] for _ in 1:(ndep + nfree)]
#     vgroup_types = append!(repeat(["state"], ndep), repeat(["control"], nfree))

#     ind = 0
#     for blockD in blockDs
#         if blocktypeof(blockD) == nlpFree
#             for i in 1:nfree
#                 append!(vgroup_ind[ndep + i], ind + i)
#             end
#             ind += nfree
#         else
#             for i in 1:ndep
#                 append!(vgroup_ind[i], ind + i)
#             end
#             ind += ndep
#         end
#     end

#     return vgroup_types, vgroup_ind
# end

# condenser = BlockSQP2.Condenser(layout)
condenser = BlockSQP2.PartialCondenser(layout, 4)

# vgroup_types, vgroup_ind = primitive_get_vsystem(layout)
# vgroup_ind .|> v -> v .-= 1

vblocks = BlockSQP2.create_vblocks(layout)

# alternative: prob = BlockSQP2Problem(...)
prob = BlockSQP2.Problem(
    f, g, grad_f, BlockSQP2.fnothing,
    collect(lb_var), collect(ub_var), lb_con, ub_con,
    collect(x_start), zeros(axlength(vAxis) + axlength(cAxis));
    blockIdx = hessBlockIndexZeroBased(layout), jac_g_row = ROW, jac_g_colind = COLIND, jac_g_nz = jac_gNZ,
    vblocks = BlockSQP2.create_vblocks(layout), condenser = condenser #, vgroup_types = vgroup_types, vgroup_ind = vgroup_ind
)
opts = BlockSQP2.sparse_options()
opts.max_extra_steps = 0
# opts.automatic_scaling = true
opts.max_conv_QPs = 4
opts.conv_strategy = "reduced_regularization"

opts.print_level = 1
opts.print_colored = true
stats = BlockSQP2.Stats("./")

meth = BlockSQP2.Solver(prob, opts, stats)

init!(meth)
run!(meth, 200, 0)
finish!(meth)

BlockSQP2.get_primal_solution(meth)
x_opt = BlockSQP2.get_primal_solution(meth)
x_opt = ComponentArray(x_opt, layout.vLayout.ax)

@info "Plotting solution ..."

using CairoMakie
using GLMakie

opt_x = hcat(x_init, (states .|> st -> x_opt[st]) |> splat(hcat))
opt_u = (controls .|> ctrl -> x_opt[ctrl]) |> splat(hcat)

fig, _ = Figure(), nothing
ax = CairoMakie.Axis(fig[1, 1])
Tgrid = range(0, 12, N + 1)
lines!(Tgrid, opt_x[1, :], label = "x₁")
lines!(Tgrid, opt_x[2, :], label = "x₂")
stairs!(Tgrid[1:(end - 1)], opt_u[1, :], label = "u", color = :red3)
fig[1, 2] = Legend(fig, ax, framevisible = false)

deactivate_interaction!(ax, :scrollzoom)
deactivate_interaction!(ax, :dragpan)
deactivate_interaction!(ax, :rectanglezoom)

screen = display(fig)
wait(screen)
