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
            kwargs...
            )
    if isnothing(vblocks)
        vblocks = BlockSQP2.vblock[]
    end
    return OptimizationCache(prob, opt; 
        callback = callback, progress = progress, maxiters = maxiters,
        options=options, blockIdx = blockIdx, vblocks = vblocks, layout = layout,
        condenser = condenser, kwargs..., cons_jac_prototype = prob.f.cons_jac_prototype)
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


function SciMLBase.__solve(
    cache::OptimizationCache{O,IIP,F,RC,LB,UB,LC,UC,S,P,C,M}
 ) where {O<:BlockSQP2Optimizer,IIP,F,RC,LB,UB,LC,UC,S,P,C,M}
    local x
    
    num_cons = cache.ucons === nothing ? 0 : length(cache.ucons)
    num_x = length(cache.u0)
    T = eltype(cache.u0)
    
    opts = cache.solver_args.options
    callback = cache.callback
    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(cache.solver_args.maxtime)
    
    __map_optimizer_args!(cache, opts; callback = callback,
                maxiters = maxiters, maxtime = maxtime,
                abstol = cache.solver_args.abstol, reltol = cache.solver_args.reltol,
                cache.solver_args...)
    
    _blockIdx = Cint[0, num_x]
    _vblocks = BlockSQP2.vblock[]
    _condenser = nothing
    
    if !isnothing(cache.solver_args.layout) 
        _layout = cache.solver_args.layout
        _blockIdx = hessBlockIndexZeroBased(_layout)
        _vblocks = create_vblocks(_layout)
        
        #Deactivate this for now, requiring explicit passing of a condenser.
        # _condenser = BlockSQP2.Condenser(_layout)
    end
    if !isnothing(cache.solver_args.condenser)
        _condenser = cache.solver_args.condenser
    end
    if length(cache.solver_args.vblocks) > 0
        _vblocks = cache.solver_args.vblocks
    end
    if !isnothing(cache.solver_args.blockIdx)
        _blockIdx = cache.solver_args.blockIdx
    end
    
    _loss = function (θ)
        x = cache.f(θ, cache.p)
        return only(x)
    end
    
    _g = function(θ)
        g_ = similar(θ)
        cache.f.grad(g_, θ)
        return g_
    end
    
    _cons = begin
        if num_cons > 0
            function(θ)
                c_ = zeros(eltype(θ), num_cons)
                cache.f.cons(c_, θ)
                return c_
            end
        else
            (x) -> zeros(eltype(x), 1) # dummy constraint that it doesnt crash, TODO: FIX THIS
        end
    end
    
    _jac_cons = begin
        if num_cons > 0
            function(θ)
                J = zeros(eltype(θ), num_cons, num_x)
                cache.f.cons_j(J, θ)
                return J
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
        prototype = cache.solver_args.cons_jac_prototype
        if !(prototype isa SparseMatrixCSC)
            throw(ArgumentError("blockSQP2 started in sparse mode, but no cons_jac_prototype provided to the OptimizationProblem/Function."))
        end
        if size(prototype) != (num_cons, num_x)
            throw(DimensionMismatch("cons_jac_prototype has size $(size(prototype)), expected $((num_cons, num_x))."))
        end
        
        rows, cols, _ = findnz(prototype)
        indices = CartesianIndex.(rows, cols)
        jac_nz = x -> begin
            J = similar(prototype, eltype(x))
            fill!(nonzeros(J), zero(eltype(x)))
            cache.f.cons_j(J, x)
            return J[indices]
        end
        
        rowvals(prototype) .- 1, SparseArrays.getcolptr(prototype) .- 1, jac_nz
    end

    num_cons = max(1, num_cons)
    _lb = isnothing(cache.lb) ? -Inf * ones(T, num_x) : cache.lb
    _ub = isnothing(cache.ub) ? Inf * ones(T, num_x) : cache.ub
    _lb_cons = isnothing(cache.lcons) ? -Inf * ones(T, num_cons) : cache.lcons
    _ub_cons = isnothing(cache.ucons) ? Inf * ones(T, num_cons) : cache.ucons
    
    _lambda_0 = zeros(T, num_x+num_cons)
    
    
    stats = BlockSQP2.Stats("./")
    
    _lb = BlockSQP2.__lowerbounds(_lb)
    _ub = BlockSQP2.__upperbounds(_ub)
    _u0 = BlockSQP2.__initial_values(cache.u0)
    
    sqp_prob = BlockSQP2.Problem(_loss, _cons, _g, _jac_cons,
                            _lb, _ub, _lb_cons, _ub_cons,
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
                u = _iterate,
                objective = _obj[1])
            cret = cache.callback(state, _obj)
            (cret || BlockSQP2.is_success(ret)) && break
        end
    end
    BlockSQP2.finish!(meth)
    t1 = time()
    
    x_opt = BlockSQP2.get_primal_solution(meth)
    lambda = BlockSQP2.get_dual_solution(meth)
    f_opt = _loss(x_opt)
    retcode = BlockSQP2.is_success(ret) ? SciMLBase.ReturnCode.Success : SciMLBase.ReturnCode.Default
    
    SciMLBase.build_solution(cache, cache.opt,
    x_opt, f_opt;
         (; original = (ret = ret, multiplier = lambda, solve_time = t1 - t0, solve_it = Int64(BlockSQP2.get_itCount(meth))), retcode = retcode,
            )...)
end

end # module OptimizationExtension
