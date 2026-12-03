using BlockSQP2, BlockSQP2.NLPlayouts, ComponentArrays, Corleone
using LuxCore, OrdinaryDiffEqTsit5, Random, SparseArrays, Test

@testset "Corleone shooting layout" begin
    ode = ODEProblem((u, p, t) -> [p[1], 1.0], [1.0, 0.0], (0.0, 3.0), [2.0, 3.0])
    shooting = ShootingLayer(ode, Tsit5(),
        Tunable(1; kind = Val(:variable)) => [0.0, 0.5, 1.0, 2.0],
        Tunable(2; kind = Val(:variable)) => [1.0, 2.0],
        Constant(2; kind = Val(:parameter)) => nothing)
    ps, st = LuxCore.setup(MersenneTwister(1), shooting)
    @test_throws ArgumentError get_layout(shooting, ps, st)
    ps, st = add_parameter_segments!(shooting, ps, st)
    prob = CorleoneDynamicOptProblem(shooting, :(u₁(3.0)), :(u₂(0.5)); ps, st, lcons = 0.0, ucons = Inf)
    layout = get_layout(prob)
    @test layout.vLayout.ordering == NLPlayouts.Ordering.stages
    vars, cons = get_preLayouts(prob)
    @test collect(to_ComponentArray(vars)) == 1:9
    @test to_Vector(to_UR(cons)) == 1:8
    @test layout.vLayout.permutation == [1, 7, 2, 3, 5, 8, 4, 6, 9]
    @test layout.cLayout.permutation == [1, 3, 4, 5, 6, 2, 7, 8]
    @test hessBlockIndexZeroBased(layout) == [0, 3, 6, 9]
    packed_layout = get_layout(shooting, ComponentArray(ps), st; nuser = 1)
    @test packed_layout.vLayout.permutation == layout.vLayout.permutation
    @test packed_layout.cLayout.permutation == layout.cLayout.permutation
    @test BlockSQP2.condensed_nBlocks(BlockSQP2.Condenser(layout)) == 1
    @test BlockSQP2.PartialCondenser(layout, 1) isa BlockSQP2.Condenser

    ev = EvaluationLayer(shooting, :gain, :(u₁(1.0)); gain = 3.0)
    ep, es = LuxCore.setup(MersenneTwister(1), ev)
    prob_ev = CorleoneDynamicOptProblem(ev; ps = merge(ep, (; shooting = ps)),
        st = merge(es, (; shooting = st)), lcons = -Inf, ucons = Inf)
    @test hessBlockSizes(get_layout(prob_ev)) == [3, 3, 3, 1]
    @test last(get_layout(prob_ev).vLayout.permutation) == 10

    coupled = CorleoneDynamicOptProblem(shooting, :(p₁(0.1) * p₁(2.1)); ps, st)
    @test_throws ArgumentError get_layout(coupled)
    affine = CorleoneDynamicOptProblem(shooting, :(p₁(0.1) + p₁(2.1)); ps, st)
    # This fixture has affine dynamics and matching rows as well.
    @test hessBlockSizes(get_layout(affine; hessian_pattern = spzeros(Bool, 9, 9))) == [3, 3, 3]

    single = ShootingLayer(ode, Tsit5())
    sl = get_layout(single)
    @test hessBlockSizes(sl) == [2]
    @test isempty(sl.cLayout.permutation)
    @test isempty(blocks_of_type(nlpShootingStages, sl.vLayout))

    # Nonadjacent states 1 and 3 share a lookup. Boundary matching rows
    # still order the three dependent coordinates by physical state.
    grouped = ShootingLayer(ODEProblem((u, p, t) -> zero(u), ones(3), (0.0, 2.0), Float64[]), Tsit5(),
        Tunable([1, 3]; kind = Val(:variable)) => [1.0],
        Tunable(2; kind = Val(:variable)) => [0.0, 1.0])
    gl = get_layout(grouped)
    @test gl.vLayout.permutation == [3, 1, 4, 2]
    @test hessBlockSizes(gl) == [1, 3]
end
