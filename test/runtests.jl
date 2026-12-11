using Test
using SafeTestsets

@testset "BlockSQP2.jl " begin
    @safetestset "Code quality (Aqua.jl)" begin
        using Aqua
        using BlockSQP2
        Aqua.test_all(BlockSQP2)
    end
    @safetestset "Rosenbrock" begin
        using BlockSQP2
        using Optimization
        using Test
        using ForwardDiff
        using SparseArrays
        using OptimizationMOI, Ipopt
        using Symbolics
        rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
        x0 = zeros(2)
        _p = [1.0, 1.0]

        cons(res, x, p) = (res .= [x[1]^2 + x[2]^2, x[1] * x[2]])
        optprob_wcons = OptimizationFunction(
            rosenbrock, Optimization.AutoForwardDiff();
            cons = cons, cons_jac_prototype = sparse(ones(2, 2))
        )
        prob_wcons = OptimizationProblem(optprob_wcons, x0, _p, lcons = [-Inf, -1.0], ucons = [0.8, 2.0])
        sol_bsqp_wcons = solve(prob_wcons, BlockSQP2.Optimizer())
        sol_ipopt_wcons = solve(prob_wcons, Ipopt.Optimizer())

        optprob_wocons = OptimizationFunction(rosenbrock, Optimization.AutoForwardDiff())
        prob_wocons = OptimizationProblem(optprob_wocons, x0, _p)
        sol_bsqp_wocons = solve(prob_wocons, BlockSQP2.Optimizer())
        sol_ipopt_wocons = solve(prob_wocons, Ipopt.Optimizer())

        @testset "Successful optimization" begin
            @test sol_bsqp_wcons.retcode == ReturnCode.Success
            @test sol_ipopt_wcons.retcode == ReturnCode.Success
            @test sol_bsqp_wocons.retcode == ReturnCode.Success
            @test sol_ipopt_wocons.retcode == ReturnCode.Success
        end
        @testset "Primal solution" begin
            @test isapprox(sol_bsqp_wcons.u, sol_ipopt_wcons.u; atol = 1.0e-5)
            @test isapprox(sol_bsqp_wocons.u, sol_ipopt_wocons.u; atol = 1.0e-5)
        end

        @testset "Lagrange multiplier" begin
            @test isapprox(
                sol_bsqp_wcons.original.multiplier,
                sol_ipopt_wcons.original.inner.mult_g; atol = 1.0e-5
            )
        end

        @testset "Cache" begin
            cache = Optimization.init(prob_wocons, BlockSQP2.Optimizer())
            sol = Optimization.solve!(cache)
            @test sol.retcode == ReturnCode.Success
        end

        @testset "Callback" begin
            cb(x, l) = begin
                println(l)
                return false
            end

            cb1(x, l) = begin
                println(l)
                return x.iter > 5 # Stop after five iterations
            end

            sol_bsqp_wcons_cb = solve(prob_wcons, BlockSQP2.Optimizer(); callback = cb)
            sol_bsqp_wcons_cb1 = solve(prob_wcons, BlockSQP2.Optimizer(); callback = cb1)

            @test sol_bsqp_wcons_cb.retcode == ReturnCode.Success
            @test sol_bsqp_wcons_cb1.retcode == ReturnCode.Default
        end
    end

    @safetestset "Sparse problems" begin
        using BlockSQP2
        using Optimization
        using Test
        using ForwardDiff
        using SparseArrays
        using OptimizationMOI, Ipopt
        _f(x, p) = x[1]^2 - 0.5 * x[2]^2
        _g(res, x, p) = res .= [x[1] - x[2]]

        x0 = [10.0, 10.0]
        bounds = (; lcons = [0.0], ucons = [0.0])
        no_prototype = OptimizationFunction(_f, Optimization.AutoForwardDiff(); cons = _g)
        prob_no_prototype = OptimizationProblem(no_prototype, x0, Float64[]; bounds...)
        @test_throws ArgumentError solve(prob_no_prototype, BlockSQP2.Optimizer())

        prototype = spzeros(Float64, [1, 1], [1, 2], 1, 2)
        optprob_wcons = OptimizationFunction(
            _f, Optimization.AutoForwardDiff();
            cons = _g, cons_jac_prototype = prototype
        )
        prob = OptimizationProblem(optprob_wcons, x0, Float64[]; bounds...)
        using Symbolics
        using Optimization.SciMLBase

        blockIdx_calc = BlockSQP2.compute_hessian_blocks(prob)
        sol_sparse_1 = solve(prob, BlockSQP2.Optimizer(); blockIdx = blockIdx_calc)
        sol_sparse_2 = solve(prob, BlockSQP2.Optimizer(); blockIdx = [0, 1, 2])
        options = BlockSQP2.Options(sparse = true, hess_approx = :SR1)
        sol_sparse_3 = solve(prob, BlockSQP2.Optimizer(); options = options)
        @test SciMLBase.successful_retcode(sol_sparse_1) && SciMLBase.successful_retcode(sol_sparse_2) && SciMLBase.successful_retcode(sol_sparse_3)
        @test isapprox(sol_sparse_1.u, sol_sparse_2.u; atol = 1.0e-5)
        @test isapprox(sol_sparse_2.u, sol_sparse_3.u; atol = 1.0e-5)
    end
    @safetestset "Optimization layout permutations" begin
        using BlockSQP2, BlockSQP2.NLPlayouts, ForwardDiff, Optimization, SparseArrays, Test
        using Optimization.SciMLBase: successful_retcode

        objective(x, _) = (x[1]^2 + 2x[2]^2 + 3x[3]^2) / 2
        function constraints!(res, x, _)
            res[1] = x[1] + 2x[3]
            res[2] = x[2] - 3x[3]
            return nothing
        end
        variables = Layout(TupleBD[(BlockDescriptor{nlpHess}(), [3, 1, 2])])
        constraints = Layout(TupleBD[(BlockDescriptor{nlpConstraints}(), [2, 1])])
        layout = NLPlayout(variables, constraints)
        prototype = spzeros(Float64, [1, 2, 1, 2], [1, 2, 3, 3], 2, 3)
        optimizer = BlockSQP2.Optimizer()
        for sparse in (false, true)
            optfun = OptimizationFunction(
                objective, AutoForwardDiff();
                cons = constraints!, cons_jac_prototype = sparse ? prototype : nothing
            )
            prob = OptimizationProblem(
                optfun, [0.2, 0.3, 0.1];
                lb = [-Inf, -Inf, 0.0], ub = [Inf, Inf, 0.2],
                lcons = [1.0, 4.0], ucons = [1.0, 4.0]
            )
            reference = solve(prob, optimizer; options = BlockSQP2.Options(; sparse))
            seen = Ref(false)
            function callback(state, value)
                seen[] = true
                @test value ≈ objective(state.u, nothing)
                if state.iter == 1
                    @test 0 ≤ state.u[3] ≤ 0.2 + 1.0e-8
                end
                return false
            end
            sol = solve(prob, optimizer; layout, callback, options = BlockSQP2.Options(; sparse))
            @test seen[]
            @test successful_retcode(sol)
            @test sol.u ≈ [1.0, 4.0, 0.0] atol = 1.0e-6
            @test sol.original.multiplier ≈ reference.original.multiplier atol = 1.0e-6
        end
    end
    @safetestset "LP on unit circle" begin
        using BlockSQP2
        using Optimization
        using Test
        using ForwardDiff
        using SparseArrays
        using OptimizationMOI, Ipopt

        lin_ex(x, p) = sum(x)
        function cons_unit(res, x, p)
            res .= sum(x .^ 2)
        end
        x0 = ones(2)

        optprob_lin = OptimizationFunction(
            lin_ex, Optimization.AutoForwardDiff();
            cons = cons_unit, cons_jac_prototype = sparse([1.0 1.0])
        )
        prob_lin = OptimizationProblem(optprob_lin, x0, Float64[], lcons = [1.0], ucons = [1.0])

        sol_bsqp = solve(prob_lin, BlockSQP2.Optimizer())
        sol_ipopt = solve(prob_lin, Ipopt.Optimizer())

        @testset "Primal solution" begin
            @test isapprox(sol_bsqp.u, sol_ipopt.u; atol = 1.0e-5)
        end
        @testset "Lagrange multiplier" begin
            @test isapprox(
                sol_bsqp.original.multiplier,
                sol_ipopt.original.inner.mult_g; atol = 1.0e-5
            )
        end

    end
    @safetestset "compute_hessian_blocks" begin
        using BlockSQP2
        using Optimization
        using Symbolics
        using Test
        using LinearAlgebra
        H1 = [1 0 ; 0 1]
        blocks_h1 = BlockSQP2.compute_hessian_blocks(H1)
        @test blocks_h1 == [0, 1, 2]

        block1, block2 = diagm(ones(3)), ones(2, 2)
        H2 = [block1 zeros(3, 2); zeros(2, 3) block2]
        blocks_h2 = BlockSQP2.compute_hessian_blocks(H2)
        @test blocks_h2 == [0, 1, 2, 3, 5]

        H3 = ones(4, 4)
        blocks_h3 = BlockSQP2.compute_hessian_blocks(H3)
        @test blocks_h3 == [0, 4]
    end
    @safetestset "Lotka Volterra manual MS" begin
        include("examples/test_lotka.jl")
    end
    @safetestset "NLP layouts and condensing" begin
        include("layouts.jl")
    end
    @safetestset "BlockOptStructures layouts" begin
        include("blockoptstructures_layout.jl")
    end
    @safetestset "Lotka Volterra multistage RK4" begin
        include("examples/test_lotka_multistage.jl")
    end

    @safetestset "Corleone layout extension" begin
        include("corleone_layout.jl")
    end

    @safetestset "Lotka Volterra Corleone MS" begin
        include("examples/test_lotka_Corleone.jl")
    end
    @safetestset "Lotka Volterra multistage Corleone" begin
        include("examples/test_lotka_multistage_Corleone.jl")
    end
end
