using BlockSQP2, BlockSQP2.NLPlayouts
using LinearAlgebra, SparseArrays, Test

@testset "Multistage layout validation" begin
    # The descriptor example's second shooting system starts with a dependent
    # block belonging to the phase link, outside its own Matchings group.
    @testset "Two shooting systems" begin
        include("../examples/example_MultiStage.jl")
        @test hessBlockSizes(nlpLayout) == [1, 3, 3, 3, 3, 3, 3, 2]
        @test subrange(SM, cLayout) == 7:8
        _, children = only(cLayoutVec)
        first_group, _, second_group = children
        extra = BlockDescriptor{nlpMultiStageMatching}(parent = MSTM, tag = :extra)
        invalid = (
            PreTupleBD[first_group, (SM, 3), second_group],
            PreTupleBD[second_group, (SM, 2), first_group],
            PreTupleBD[first_group, (SM, 2), second_group, (extra, 2)],
        )
        for rows in invalid
            @test_throws AssertionError NLPlayout(vLayout, Layout(to_UR(PreTupleBD[(MSTM, rows)])))
        end
    end

    @testset "Nested stage with dependent states only" begin
        outer_rows = BlockDescriptor{nlpMultiStageMatchings}()
        outer = BlockDescriptor{nlpMultiStage}(matchings = outer_rows)
        inner_rows = BlockDescriptor{nlpMultiStageMatchings}(parent = outer_rows)
        inner = BlockDescriptor{nlpMultiStage}(parent = outer, matchings = inner_rows)
        initial = BlockDescriptor{nlpHess}(parent = outer)
        initial_free = BlockDescriptor{nlpFree}(parent = initial)
        before = BlockDescriptor{nlpHess}(parent = inner)
        after = BlockDescriptor{nlpHess}(parent = inner)
        before_state = BlockDescriptor{nlpDependent}(parent = before)
        after_state = BlockDescriptor{nlpDependent}(parent = after)
        before_free = BlockDescriptor{nlpFree}(parent = before)
        after_free = BlockDescriptor{nlpFree}(parent = after)
        outer_link = BlockDescriptor{nlpMultiStageMatching}(parent = outer_rows)
        inner_link = BlockDescriptor{nlpMultiStageMatching}(parent = inner_rows)
        link_first = BlockDescriptor{nlpConstraints}(parent = outer_link)
        link_second = BlockDescriptor{nlpConstraints}(parent = outer_link)
        stages = PreTupleBD[
            (initial, [(initial_free, 1)]), (
                inner, [
                    (before, [(before_state, 2), (before_free, 0)]),
                    (after, [(after_state, 3), (after_free, 0)]),
                ],
            ),
        ]
        rows = PreTupleBD[
            (outer_link, [(link_first, 1), (link_second, 1)]),
            (inner_rows, [(inner_link, 3)]),
        ]
        layout = NLPlayout(
            Layout(to_UR(PreTupleBD[(outer, stages)])),
            Layout(to_UR(PreTupleBD[(outer_rows, rows)]))
        )
        @test hessBlockSizes(layout) == [1, 2, 3]
        @test subkeys(initial, layout.vLayout) == [initial_free.tag]
        @test subkeys(initial_free, layout.vLayout) isa Vector{Symbol}
        @test isempty(subkeys(initial_free, layout.vLayout))
        @test subkeys(before, layout.vLayout) == [before_state.tag, before_free.tag]
        @test subrange(outer_link, layout.cLayout) == 1:2
        @test subrange(inner_link, layout.cLayout) == 3:5
        @test [b.size for b in first(BlockSQP2.create_condenser_args(layout))] == [1, 2, 0, 3, 0]
        @test isnothing(BlockSQP2.PartialCondenser(layout; split_policy = :subsystems))
        condenser = BlockSQP2.Condenser(layout, 0)
        jacobian = sparse(
            [
                -1.0  1  0  0  0  0
                -2.0  0  1  0  0  0
                0.0 -1  0  1  0  0
                0.0  0 -1  0  1  0
                0.0 -1 -1  0  0  1
            ]
        )
        blocks = [[2.0;;], Matrix{Float64}(I, 2, 2), Matrix{Float64}(I, 3, 3)]
        gradient, jac, hess, _, _, _, _ = BlockSQP2.full_condense!(
            condenser, ones(6), jacobian, blocks, fill(-Inf, 6), fill(Inf, 6), zeros(5), zeros(5)
        )
        @test size(jac) == (0, 1)
        @test gradient ≈ [10.0]
        @test only(hess) ≈ [21.0;;]
    end
end

@testset "Condensing and recovery with a retained equality" begin
    matchings = BlockDescriptor{nlpMatchings}()
    shooting = BlockDescriptor{nlpShootingStages}(matchings = matchings)
    first_hessian = BlockDescriptor{nlpHess}(parent = shooting)
    next_hessian = BlockDescriptor{nlpHess}(parent = shooting)
    initial = BlockDescriptor{nlpFree}(parent = first_hessian)
    state = BlockDescriptor{nlpDependent}(parent = next_hessian)
    control = BlockDescriptor{nlpFree}(parent = next_hessian)
    matching = BlockDescriptor{nlpMatching}(parent = matchings)
    retained = BlockDescriptor{nlpConstraints}()
    variables = PreTupleBD[
        (
            shooting, PreTupleBD[
                (first_hessian, [(initial, 1)]), (next_hessian, [(state, 1), (control, 1)]),
            ],
        ),
    ]
    rows = PreTupleBD[(matchings, [(matching, 1)]), (retained, 1)]
    layout = NLPlayout(Layout(to_UR(variables)), Layout(to_UR(rows)))
    @test hessBlockIndexZeroBased(layout) == [0, 1, 3]
    missing_initial_free = PreTupleBD[
        (
            shooting, PreTupleBD[
                (first_hessian, 1), (next_hessian, [(state, 1), (control, 1)]),
            ],
        ),
    ]
    @test_throws AssertionError NLPlayout(Layout(to_UR(missing_initial_free)), layout.cLayout)
    missing_free = PreTupleBD[
        (
            shooting, PreTupleBD[
                (first_hessian, [(initial, 1)]), (next_hessian, [(state, 1)]),
            ],
        ),
    ]
    @test_throws AssertionError NLPlayout(Layout(to_UR(missing_free)), layout.cLayout)
    @test_throws AssertionError NLPlayout(
        layout.vLayout,
        Layout(to_UR(PreTupleBD[(matchings, [(matching, 2)]), (retained, 1)]))
    )

    blocks = [[2.0;;], [3.0 0.5; 0.5 4.0]]
    objective = [0.5, 1.0, -0.5]
    jacobian = sparse([-2.0 1.0 0.0; 1.0 0.0 -1.0])
    right_side = [0.4, -0.2]
    hessian = [2.0 0.0 0.0; 0.0 3.0 0.5; 0.0 0.5 4.0]
    reference = [hessian jacobian'; jacobian zeros(2, 2)] \ vcat(-objective, right_side)
    condenser = BlockSQP2.Condenser(layout, 0)
    lb, ub = fill(-Inf, 3), fill(Inf, 3)
    @test_throws DimensionMismatch BlockSQP2.full_condense!(
        condenser, objective, spzeros(3, 2), blocks, lb, ub, right_side, right_side
    )

    input = SparseMatrixCSC{Float32, Int32}(jacobian)
    input_copy = copy(input)
    gradient, jac, hess, _, _, lower, upper = BlockSQP2.full_condense!(
        condenser, objective, input, blocks, lb, ub, right_side, right_side
    )
    @test input == input_copy
    @test lower == upper
    @test jac isa SparseMatrixCSC
    @test size(jac) == (1, 2)
    @test jac == sparse([1.0 -1.0])
    condensed = [only(hess) jac'; jac zeros(1, 1)] \ vcat(-gradient, lower)
    # Native multipliers use the opposite sign from the KKT system above.
    restored, multipliers = BlockSQP2.recover_var_mult(condenser, condensed[1:2], [0.0, 0.0, -condensed[3]])
    @test restored ≈ reference[1:3]
    @test multipliers[1:3] ≈ zeros(3) atol = 1.0e-10
    @test multipliers[4:5] ≈ -reference[4:5]

    # The retained row has no nonzeros in this second subproblem. Reuse the
    # condenser and check that the earlier CSC result owns its storage.
    zero_row = sparse([-2.0 1.0 0.0; 0.0 0.0 0.0])
    _, empty_jac, _, _, _, _, _ = BlockSQP2.full_condense!(
        condenser, objective, zero_row, blocks, lb, ub, [0.4, 0.0], [0.4, 0.0]
    )
    @test size(empty_jac) == (1, 2)
    @test nnz(empty_jac) == 0
    @test jac == sparse([1.0 -1.0])
end
