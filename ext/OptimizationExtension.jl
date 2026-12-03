module OptimizationExtension

using BlockSQP2, BlockSQP2.SparseArrays, BlockSQP2.NLPlayouts
using OptimizationBase, OptimizationBase.SciMLBase

SciMLBase.allowsbounds(::BlockSQP2Optimizer) = true
SciMLBase.allowsconstraints(::BlockSQP2Optimizer) = true
SciMLBase.allowscallback(::BlockSQP2Optimizer) = true
SciMLBase.requiresgradient(::BlockSQP2Optimizer) = true
SciMLBase.requiresconsjac(::BlockSQP2Optimizer) = true
SciMLBase.supports_opt_cache_interface(::BlockSQP2Optimizer) = true
SciMLBase.has_init(::BlockSQP2Optimizer) = true

# @info "Loading Optimization(Base).jl extension for BlockSQP2..."

function SciMLBase.__init(
            prob::SciMLBase.OptimizationProblem, opt::BlockSQP2Optimizer,
            ;
            callback = OptimizationBase.DEFAULT_CALLBACK,
            progress = false, maxiters = nothing,
            options::BlockSQP2.Options=BlockSQP2.Options(),
            blockIdx::Union{Vector{<:Integer}, Nothing} = nothing,
            vblocks::Union{Vector{BlockSQP2.vblock}, Nothing} = BlockSQP2.vblock[],
            condenser::Union{BlockSQP2.Condenser, Nothing} = nothing,
            layout::Union{NLPlayouts.NLPlayout, Nothing} = nothing,
            N_pcond::Union{Int, Nothing} = nothing,
            kwargs...
            )
    if isnothing(vblocks)
        vblocks = BlockSQP2.vblock[]
    end
    return OptimizationCache(prob, opt; 
        callback = callback, progress = progress, maxiters = maxiters,
        options=options, blockIdx = blockIdx, vblocks = vblocks, layout = layout,
        condenser = condenser, N_pcond = N_pcond, cons_jac_prototype = prob.f.cons_jac_prototype, kwargs...)
end

function __map_optimizer_args!(cache::OptimizationCache,
    opts::BlockSQP2.Options;
    callback = nothing,
    maxiters::Union{Number, Nothing} = nothing,
    maxtime::Union{Number, Nothing} = nothing,
    abstol::Union{Number, Nothing} = nothing,
    reltol::Union{Number, Nothing} = nothing,
    kwargs...)

    for j in kwargs
        if j.first in fieldnames(BlockSQP2.Options)
            setproperty!(opts, j.first, j.second)
        end
    end

    if !isnothing(maxiters)
        opts.maxiters = maxiters
    end

    if !isnothing(maxtime)
        @warn "common maxtime is currently not used by $(opts)"
    end

    if !isnothing(reltol)
        @warn "common reltol is currently not used by $(opts)"
    end

    if !isnothing(abstol)
        opts.opt_tol = abstol
    end

    return nothing
end

ordered(values, indices) = values[indices]
ordered(values, ::Base.OneTo) = values

function solver_order(layout, n, description)
    isnothing(layout) && return Base.OneTo(n)
    permutation = layout.permutation
    length(permutation) == n ||
        throw(DimensionMismatch("The layout has $(length(permutation)) $description, expected $n."))
    isperm(permutation) || throw(ArgumentError("Invalid $description permutation in the layout."))
    return permutation == Base.OneTo(n) ? Base.OneTo(n) : collect(permutation)
end

original_order(indices::Base.OneTo) = indices
original_order(indices) = invperm(indices)

function SciMLBase.__solve(
    cache::OptimizationCache{O,IIP,F,RC,LB,UB,LC,UC,S,P,C,M}
 ) where {O<:BlockSQP2Optimizer,IIP,F,RC,LB,UB,LC,UC,S,P,C,M}
    num_cons = cache.ucons === nothing ? 0 : length(cache.ucons)
    num_x = length(cache.u0)
    T = eltype(cache.u0)
    
    opts = cache.solver_args.options
    callback = cache.callback
    layout = cache.solver_args.layout
    # Each permutation maps a solver position to its original position.
    var_order = solver_order(isnothing(layout) ? nothing : layout.vLayout, num_x, "variables")
    con_order = solver_order(isnothing(layout) ? nothing : layout.cLayout, num_cons, "constraints")
    original_vars = original_order(var_order)
    original_cons = original_order(con_order)
    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(cache.solver_args.maxtime)
    
    __map_optimizer_args!(cache, opts; callback = callback,
                maxiters = maxiters, maxtime = maxtime,
                abstol = cache.solver_args.abstol, reltol = cache.solver_args.reltol,
                cache.solver_args...)
    
    _blockIdx = Cint[0, num_x]
    _vblocks = BlockSQP2.vblock[]
    _condenser = cache.solver_args.condenser

    if !isnothing(layout)
        _blockIdx = hessBlockIndexZeroBased(layout)
        _vblocks = create_vblocks(layout)
        if isnothing(_condenser) && opts.sparse
            args = BlockSQP2.create_condenser_args(layout)
            if args != (nothing,)
                # Each partial target needs at least one match to eliminate.
                max_splits = minimum(target -> max(1, fld(target.n_stages, 2)), last(args))
                splits = something(cache.solver_args.N_pcond, min(4, max_splits))
                1 <= splits <= max_splits ||
                    throw(ArgumentError("N_pcond must be between 1 and $max_splits for this layout."))
                _condenser = BlockSQP2.PartialCondenser(args..., splits)
            end
        end
    end
    if length(cache.solver_args.vblocks) > 0
        _vblocks = cache.solver_args.vblocks
    end
    if !isnothing(cache.solver_args.blockIdx)
        _blockIdx = cache.solver_args.blockIdx
    end
    
    _loss = function (θ)
        x = cache.f(ordered(θ, original_vars), cache.p)
        return only(x)
    end
    
    _g = function(θ)
        g_ = similar(θ)
        cache.f.grad(g_, ordered(θ, original_vars))
        return ordered(g_, var_order)
    end
    
    _cons = begin
        if num_cons > 0
            function(θ)
                c_ = zeros(eltype(θ), num_cons)
                cache.f.cons(c_, ordered(θ, original_vars))
                return ordered(c_, con_order)
            end
        else
            (x) -> zeros(eltype(x), 1) # dummy constraint that it doesnt crash, TODO: FIX THIS
        end
    end
    
    prototype = cache.solver_args.cons_jac_prototype
    _jac_cons = begin
        if num_cons > 0
            function(θ)
                J = if prototype isa SparseMatrixCSC
                    buffer = similar(prototype, eltype(θ))
                    fill!(nonzeros(buffer), zero(eltype(θ)))
                    buffer
                else
                    zeros(eltype(θ), num_cons, num_x)
                end
                cache.f.cons_j(J, ordered(θ, original_vars))
                return Matrix(J[con_order, var_order])
            end
        else
            (x) -> zeros(eltype(x), 1, num_x)
        end
    end
    
    jac_g_row, jac_g_col, jac_g_nz = if !opts.sparse
        Cint[], Cint[], BlockSQP2.fnothing
    elseif num_cons == 0
        Cint[], zeros(Cint, num_x + 1), x -> eltype(x)[]
    else
        if !(prototype isa SparseMatrixCSC)
            throw(ArgumentError("blockSQP2 started in sparse mode, but no cons_jac_prototype provided to the OptimizationProblem/Function."))
        end
        if size(prototype) != (num_cons, num_x)
            throw(DimensionMismatch("cons_jac_prototype has size $(size(prototype)), expected $((num_cons, num_x))."))
        end
        
        rows, cols, _ = findnz(prototype)
        # Tag every stored entry, including explicitly stored zeros, before
        # permuting the pattern. CSC slicing sorts rows within each column.
        positions = SparseMatrixCSC(num_cons, num_x, copy(SparseArrays.getcolptr(prototype)),
            copy(rowvals(prototype)), collect(1:nnz(prototype)))
        positions = positions[con_order, var_order]
        indices = CartesianIndex.(rows, cols)[nonzeros(positions)]
        jac_nz = x -> begin
            J = similar(prototype, eltype(x))
            fill!(nonzeros(J), zero(eltype(x)))
            cache.f.cons_j(J, ordered(x, original_vars))
            return J[indices]
        end
        
        rowvals(positions) .- 1, SparseArrays.getcolptr(positions) .- 1, jac_nz
    end

    native_num_cons = max(1, num_cons)
    _lb = isnothing(cache.lb) ? -Inf * ones(T, num_x) : cache.lb
    _ub = isnothing(cache.ub) ? Inf * ones(T, num_x) : cache.ub
    _lb_cons = num_cons == 0 || isnothing(cache.lcons) ?
        fill(T(-Inf), native_num_cons) : ordered(cache.lcons, con_order)
    _ub_cons = num_cons == 0 || isnothing(cache.ucons) ?
        fill(T(Inf), native_num_cons) : ordered(cache.ucons, con_order)
    
    _lambda_0 = zeros(T, num_x+native_num_cons)
    
    
    stats = BlockSQP2.Stats("./")
    
    _lb = collect(ordered(BlockSQP2.__lowerbounds(_lb), var_order))
    _ub = collect(ordered(BlockSQP2.__upperbounds(_ub), var_order))
    _u0 = collect(ordered(BlockSQP2.__initial_values(cache.u0), var_order))
    
    sqp_prob = BlockSQP2.Problem(_loss, _cons, _g, _jac_cons,
                            _lb, _ub, collect(_lb_cons), collect(_ub_cons),
                            _u0, _lambda_0; 
                            blockIdx = _blockIdx,
                            vblocks = _vblocks,
                            condenser = _condenser,
                            jac_g_row = jac_g_row, jac_g_colind = jac_g_col,
                            jac_g_nz = jac_g_nz
                            )
    
    meth = BlockSQP2.Solver(sqp_prob, opts, stats)
    
    BlockSQP2.init!(meth)
    t0 = time()
    if cache.callback == OptimizationBase.DEFAULT_CALLBACK
        ret = BlockSQP2.run!(meth, opts.maxiters, 1)
    else
        for i=1:opts.maxiters
            ret = BlockSQP2.run!(meth, 1, 1)
            _iterate = BlockSQP2.get_primal_solution(meth)
            _obj = _loss(_iterate)[1]
            state = OptimizationBase.OptimizationState(iter = i,
                u = ordered(_iterate, original_vars),
                objective = _obj[1])
            cret = cache.callback(state, _obj)
            (cret || BlockSQP2.is_success(ret)) && break
        end
    end
    BlockSQP2.finish!(meth)
    t1 = time()
    
    x_opt = BlockSQP2.get_primal_solution(meth)
    lambda = BlockSQP2.get_dual_solution(meth)
    num_cons > 0 && (lambda = ordered(lambda, original_cons))
    f_opt = _loss(x_opt)
    retcode = BlockSQP2.is_success(ret) ? SciMLBase.ReturnCode.Success : SciMLBase.ReturnCode.Default
    
    SciMLBase.build_solution(cache, cache.opt,
    ordered(x_opt, original_vars), f_opt;
         (; original = (ret = ret, multiplier = lambda, solve_time = t1 - t0, solve_it = Int64(BlockSQP2.get_itCount(meth))), retcode = retcode,
            )...)
end

end # module OptimizationExtension
