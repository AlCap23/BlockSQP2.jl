using BlockSQP2, BlockSQP2.NLPlayouts, BlockOptStructures, ForwardDiff, Optimization
using SparseArrays, LinearAlgebra, Test
using Optimization.SciMLBase: successful_retcode

# Lifted explicit-Euler problem in natural order [u₀, x₁, u₁, …, x_N]: x₀ is fixed,
# row k is x_k - x_{k-1} - h (u_{k-1} x_{k-1} - x_{k-1}^3) = 0.
const N_ss, h_ss, x0_ss = 12, 0.1, 1.0
xidx(k) = 2k                 # column of x_k, k = 1:N
uidx(k) = 2k + 1             # column of u_k, k = 0:N-1
const n_ss = 2N_ss
function euler_constraints!(res, z, _ = nothing)
    for k in 1:N_ss
        xp = k == 1 ? x0_ss : z[xidx(k - 1)]
        res[k] = z[xidx(k)] - xp - h_ss * (z[uidx(k - 1)] * xp - xp^3)
    end
    return res
end
euler_objective(z, _ = nothing) = sum(abs2, z) / 2 + sum(k -> z[xidx(k)]^4, 1:N_ss) / 4

# the layout written by hand, as in the manual multiple-shooting example
function hand_layout()
    matchings = BlockDescriptor{nlpMatchings}(tag = :matchings)
    system = BlockDescriptor{nlpShootingStages}(matchings = matchings, tag = :system)
    vpre, cpre = PreTupleBD[], PreTupleBD[]
    h0 = BlockDescriptor{nlpHess}(parent = system, tag = :h0)
    push!(vpre, (h0, [(BlockDescriptor{nlpFree}(parent = h0, tag = :u0), 1)]))
    for k in 1:N_ss
        hk = BlockDescriptor{nlpHess}(parent = system, tag = Symbol(:h, k))
        free = k < N_ss ? 1 : 0
        push!(
            vpre, (
                hk, [
                    (BlockDescriptor{nlpDependent}(parent = hk, tag = Symbol(:x, k)), 1),
                    (BlockDescriptor{nlpFree}(parent = hk, tag = Symbol(:u, k)), free),
                ],
            )
        )
        push!(cpre, (BlockDescriptor{nlpMatching}(parent = matchings, tag = Symbol(:m, k)), 1))
    end
    return NLPlayout(Layout(to_UR([(system, vpre)])), Layout(to_UR([(matchings, cpre)])))
end

# the same layout derived from the derivative patterns
function derived_layout()
    z = randn(n_ss)
    J = sparse(ForwardDiff.jacobian(r -> euler_constraints!(similar(r, N_ss), r), z))
    λ = randn(N_ss)
    H = sparse(ForwardDiff.hessian(r -> euler_objective(r) + dot(λ, euler_constraints!(similar(r, N_ss), r)), z))
    return analyze(H .!= 0, J .!= 0; continuity_rows = 1:N_ss)
end

@testset "BlockOptStructures layouts" begin
    hand = hand_layout()
    s = derived_layout()
    @test nstages(s) == N_ss + 1
    layout = to_nlplayout(s)
    @test to_nlplayout(layout) === layout
    @test layout.vLayout.permutation == hand.vLayout.permutation
    @test layout.cLayout.permutation == hand.cLayout.permutation
    @test hessBlockIndexZeroBased(layout) == hessBlockIndexZeroBased(hand)
    @test [(b.size, b.dependent) for b in create_vblocks(layout)] ==
        [(b.size, b.dependent) for b in create_vblocks(hand)]
    tg(l) = [
        (t.n_stages, t.vblock_start, t.vblock_end, t.cblock_start, t.cblock_end)
            for t in last(create_condenser_args(l))
    ]
    @test tg(layout) == tg(hand)
    @test BlockSQP2.condensed_nBlocks(BlockSQP2.Condenser(s)) ==
        BlockSQP2.condensed_nBlocks(BlockSQP2.Condenser(hand))
    @test BlockSQP2.PartialCondenser(s, 2) isa BlockSQP2.Condenser

    optfun = OptimizationFunction(
        euler_objective, AutoForwardDiff();
        cons = euler_constraints!, cons_jac_prototype = sparse(Float64.(ForwardDiff.jacobian(r -> euler_constraints!(similar(r, N_ss), r), ones(n_ss))))
    )
    prob = OptimizationProblem(optfun, zeros(n_ss); lcons = zeros(N_ss), ucons = zeros(N_ss))
    for sparse in (false, true)
        options = BlockSQP2.Options(; sparse, hess_approx = :SR1)
        ref = solve(prob, BlockSQP2.Optimizer(); layout = hand, options)
        sol = solve(prob, BlockSQP2.Optimizer(); layout = s, options)
        @test successful_retcode(ref) && successful_retcode(sol)
        @test sol.u ≈ ref.u atol = 1.0e-8
        @test sol.original.solve_it == ref.original.solve_it
        @test sol.original.multiplier ≈ ref.original.multiplier atol = 1.0e-8
    end
end

include("blockoptstructures_generator.jl")

# the matching rows of every condensing target form an identity block on the
# dependent columns they eliminate
function identity_blocks(layout, J0)
    vb, cb = create_condenser_args(layout)[1:2]
    Jp = J0[layout.cLayout.permutation, layout.vLayout.permutation]
    vstart = cumsum(vcat(0, [b.size for b in vb]))
    cstart = cumsum(vcat(0, [c.size for c in cb]))
    deps = [i for (i, b) in enumerate(vb) if b.dependent]
    for (t, vi) in enumerate(deps)
        rows = (cstart[t] + 1):(cstart[t] + cb[t].size)
        cols = (vstart[vi] + 1):(vstart[vi] + vb[vi].size)
        Matrix(Jp[rows, cols]) == I || return false
    end
    return true
end

@testset "BlockOptStructures layouts of synthetic problems" begin
    for (name, case) in [
            "chain" => (;), "fixed x0" => (; fixed_x0 = true), "resets" => (; resets = true),
            "segments" => (; nseg = 1), "tree" => (; parents = [0, 1, 1, 2, 3, 3]),
            "periodic" => (; periodic = true, user_equality = true),
        ]
        g = lifted_nlp(; N = 6, case...)
        s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps, jacobian_values = g.J0)
        for parameter_copies in (:free, :dependent)
            layout = to_nlplayout(s; parameter_copies)
            @testset "$name $parameter_copies" begin
                @test sort(layout.vLayout.permutation) == 1:g.n
                @test sort(layout.cLayout.permutation) == 1:g.m
                @test identity_blocks(layout, g.J0)
                @test count(b -> !b.dependent, create_vblocks(layout)) == nstages(s)
                @test length(hessBlockSizes(layout)) == nstages(s)
                for split_policy in (:global, :subsystems)
                    args = create_condenser_args(layout; split_policy)
                    first(args) === nothing && continue
                    @test BlockSQP2.Condenser(args..., 1) isa BlockSQP2.Condenser
                end
            end
        end
        if case == (; nseg = 1)
            ndep(l) = sum(b.size for b in create_vblocks(l) if b.dependent)
            @test ndep(to_nlplayout(s; parameter_copies = :dependent)) -
                ndep(to_nlplayout(s; parameter_copies = :free)) == nstages(s) - 1
        end
        if haskey(case, :parents)
            # branching: the chain follows the first child (1-2-4), stage 3 heads a
            # second chain (3-5) and stage 6 stays uncondensed
            targets = last(create_condenser_args(to_nlplayout(s)))
            @test [t.n_stages for t in targets] == [2, 1]   # n_stages counts matchings
        end
    end
end

@testset "BlockOptStructures systems and split policies" begin
    g = lifted_nlp(; N = 6, nx = 2)
    link_rows = [r for r in g.shooting if g.dep[r] != 0 && g.rowstage[r] == 4]
    hint = setdiff(collect(g.shooting), link_rows)
    s = analyze(g.H, g.J; continuity_rows = hint, detect = true, lcons = g.lcons, ucons = g.ucons)
    @test nsystems(s) == 2 && is_system_link(s, 4)
    layout = to_nlplayout(s)
    @test length(blocks_of_type(nlpMultiStage, layout.vLayout)) == 1
    @test length(blocks_of_type(nlpMultiStageMatching, layout.cLayout)) == 1
    @test [t.n_stages for t in last(create_condenser_args(layout; split_policy = :global))] == [5]
    @test [t.n_stages for t in last(create_condenser_args(layout; split_policy = :subsystems))] == [2, 2]
    @test BlockSQP2.PartialCondenser(s, 1; split_policy = :subsystems) isa BlockSQP2.Condenser
end

@testset "BlockOptStructures global columns and options" begin
    g = lifted_nlp(; N = 4, nglob = 1)
    s = analyze(g.H, g.J; continuity_rows = g.shooting)
    err = try
        to_nlplayout(s)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("globals = :block", err.msg)
    layout = to_nlplayout(s; globals = :block)
    @test last(hessBlockSizes(layout)) == 1
    @test last(layout.vLayout.permutation) == only(g.globals)
    @test_throws ArgumentError to_nlplayout(s; parameter_copies = :other, globals = :block)
    @test_throws ArgumentError to_nlplayout(s; globals = :other)
end
