using BlockSQP2, BlockSQP2.NLPlayouts, ComponentArrays, Corleone
using LuxCore, OrdinaryDiffEqTsit5, Random, SparseArrays, Test

@testset "Corleone shooting layout" begin
    ode = ODEProblem((u, p, t) -> [p[1], 1.0], [1.0, 0.0], (0.0, 3.0), [2.0, 3.0])
    shooting = ShootingLayer(
        ode, Tsit5(),
        Tunable(1; kind = Val(:variable)) => [0.0, 0.5, 1.0, 2.0],
        Tunable(2; kind = Val(:variable)) => [1.0, 2.0],
        Constant(2; kind = Val(:parameter)) => nothing
    )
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
    ep, es = merge(ep, (; shooting = ps)), merge(es, (; shooting = st))
    prob_ev = CorleoneDynamicOptProblem(ev; ps = ep, st = es, lcons = -Inf, ucons = Inf)
    eval_layout = get_layout(prob_ev)
    @test hessBlockSizes(eval_layout) == [3, 3, 3, 1]
    @test last(eval_layout.vLayout.permutation) == 10
    @test get_layout(ev, ep, es; nuser = 1).vLayout.permutation == eval_layout.vLayout.permutation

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
    grouped = ShootingLayer(
        ODEProblem((u, p, t) -> zero(u), ones(3), (0.0, 2.0), Float64[]), Tsit5(),
        Tunable([1, 3]; kind = Val(:variable)) => [1.0],
        Tunable(2; kind = Val(:variable)) => [0.0, 1.0]
    )
    gl = get_layout(grouped)
    @test gl.vLayout.permutation == [3, 1, 4, 2]
    @test hessBlockSizes(gl) == [1, 3]
end

@testset "Corleone multistage layout" begin
    ode = ODEProblem((u, p, _) -> [p[1]], [1.0], (0.0, 2.0), [2.0])
    multiple = ShootingLayer(
        ode, Tsit5(),
        Tunable(1; kind = Val(:variable)) => [1.0],
        Tunable(1; kind = Val(:parameter)) => [1.0]
    )
    single = ShootingLayer(ode, Tsit5())
    jump = StageLinkage((xf, θ) -> xf .* θ; u0 = [1.0], θ = [1.0])
    stages = Stages(multiple, jump, single, StageLinkage([1.0]), multiple)
    model = CorleoneDynamicOptProblem(
        stages, :u₁,
        (:u₁, 2) => (; t = [0.0, 2.0], bounds = (0.0, Inf));
        parameter_constraints = (ps -> ps.stage_2.θ) => (; lb = [0.0], ub = [2.0])
    )
    layout = get_layout(model)
    @test hessBlockSizes(layout) == [1, 3, 2, 2, 2]
    @test layout.vLayout.permutation == [2, 1, 3, 5, 4, 6, 7, 9, 8, 10]
    # Path rows, both phases' shooting rows, both linkages, then parameter bounds.
    @test layout.cLayout.permutation == [3, 5, 6, 4, 1, 2, 7]
    parent_only = get_layout(stages, model.ps, model.st; nuser = 2, nparameter = 1)
    @test parent_only.vLayout.permutation == layout.vLayout.permutation
    @test parent_only.cLayout.permutation == layout.cLayout.permutation
    ps = model.ps
    reordered = (;
        ps.stage_5, ps.stage_4, ps.stage_3,
        stage_2 = (; ps.stage_2.θ, ps.stage_2.u0), ps.stage_1,
    )
    reordered_layout = get_layout(stages, reordered, model.st; nuser = 2, nparameter = 1)
    @test reordered_layout.vLayout.permutation == [9, 8, 10, 6, 7, 5, 4, 2, 1, 3]
    @test reordered_layout.cLayout.permutation == layout.cLayout.permutation
    # The nonlinear jump can couple the outgoing interval and θ. It cannot
    # couple θ with the lifted incoming interface state.
    @test get_layout(model; hessian_pattern = sparse([3], [5], [true], 10, 10)).vLayout.permutation ==
        layout.vLayout.permutation
    @test_throws ArgumentError get_layout(model; hessian_pattern = sparse([4], [5], [true], 10, 10))
    transition = StageTransition((tr, p) -> last(tr.u) .+ only(p); p = [0.5])
    merged = Stages(multiple, transition, multiple, StageLinkage([1.0]), single)
    merged_layout = get_layout(merged)
    @test hessBlockSizes(merged_layout) == [1, 4, 2, 2]
    @test merged_layout.vLayout.permutation == [2, 1, 3, 4, 6, 5, 7, 8, 9]
    @test length(blocks_of_type(nlpShootingStages, merged_layout.vLayout)) == 1
    @test length(blocks_of_type(nlpMultiStageMatching, merged_layout.cLayout)) == 1
    @test get_layout(merged; hessian_pattern = sparse([3], [6], [true], 9, 9)).vLayout.permutation ==
        merged_layout.vLayout.permutation
    @test_throws ArgumentError get_layout(merged; hessian_pattern = sparse([2], [6], [true], 9, 9))
    relaxed = StageLinkage([1.0]; bounds = ([-1.0], [1.0]))
    @test_throws ArgumentError get_layout(Stages(multiple, relaxed, single))
end
