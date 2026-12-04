struct condensing_target
    n_stages::Integer
    vblock_start::Integer
    vblock_end::Integer
    cblock_start::Integer
    cblock_end::Integer
end

mutable struct Condenser
    #Condenser constructor data
    vblock_array_obj::Ptr{Cvoid}
    cblock_array_obj::Ptr{Cvoid}
    hsize_array_obj::Ptr{Cvoid}
    target_array_obj::Ptr{Cvoid}
    
    #Actual C++ side condenser class instance
    Condenser_obj::Ptr{Cvoid}
    
    #C++ side input
    Matrix_grad_obj::Ptr{Cvoid}
    Sparse_Matrix_constr_jac::Ptr{Cvoid}
    SymMatrix_array_hess::Ptr{Cvoid}
    Matrix_lb_var::Ptr{Cvoid}
    Matrix_ub_var::Ptr{Cvoid}
    Matrix_lb_con::Ptr{Cvoid}
    Matrix_ub_con::Ptr{Cvoid}
    
    #C++ side output
    Matrix_condensed_grad_obj::Ptr{Cvoid}
    Sparse_Matrix_condensed_constr_jac::Ptr{Cvoid}
    SymMatrix_array_condensed_hess::Ptr{Cvoid}
    Matrix_condensed_lb_var::Ptr{Cvoid}
    Matrix_condensed_ub_var::Ptr{Cvoid}
    Matrix_condensed_lb_con::Ptr{Cvoid}
    Matrix_condensed_ub_con::Ptr{Cvoid}
    
    #C++ side [cond]ensed QP solution and [rest]ored uncondensed QP solution
    Matrix_xi_cond::Ptr{Cvoid}
    Matrix_lambda_cond::Ptr{Cvoid}
    Matrix_xi_rest::Ptr{Cvoid}
    Matrix_lambda_rest::Ptr{Cvoid}
    
    function Condenser(arg_vblocks::Vector{vblock}, arg_cblocks::Vector{cblock}, arg_hsizes::Vector{INT_T}, arg_targets::Vector{condensing_target}, arg_dep_bounds::INT_T = INT_T(1)) where INT_T <: Integer
        BSQP = libblockSQP2[]
        
        new_vblock_array_obj, new_cblock_array_obj, new_hsize_array_obj, new_target_array_obj = create_array_objects(arg_vblocks, arg_cblocks, arg_hsizes, arg_targets)
        
        Condenser_obj = ccall(@dlsym(BSQP, "create_Condenser"), Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Ptr{Cvoid}, Cint, Ptr{Cvoid}, Cint, Ptr{Cvoid}, Cint, Cint), new_vblock_array_obj, Cint(length(arg_vblocks)), new_cblock_array_obj, Cint(length(arg_cblocks)), new_hsize_array_obj, Cint(length(arg_hsizes)), new_target_array_obj, Cint(length(arg_targets)), Cint(arg_dep_bounds))
        if Condenser_obj == C_NULL
            ccall(@dlsym(BSQP, "delete_target_array"), Cvoid, (Ptr{Cvoid},), J_cond.target_array_obj)
            ccall(@dlsym(BSQP, "delete_hsize_array"), Cvoid, (Ptr{Cvoid},), J_cond.hsize_array_obj)
            ccall(@dlsym(BSQP, "delete_cblock_array"), Cvoid, (Ptr{Cvoid},), J_cond.cblock_array_obj)
            ccall(@dlsym(BSQP, "delete_vblock_array"), Cvoid, (Ptr{Cvoid},), J_cond.vblock_array_obj)
            error(unsafe_string(ccall(@dlsym(BSQP, "get_error_message"), Ptr{Cchar}, ())))
        end
        Condenser(Condenser_obj, new_vblock_array_obj, new_cblock_array_obj, new_hsize_array_obj, new_target_array_obj)
    end
    
    Condenser(Condenser_obj::Ptr{Cvoid}, new_vblock_array_obj::Ptr{Cvoid}, new_cblock_array_obj::Ptr{Cvoid}, new_hsize_array_obj::Ptr{Cvoid}, new_target_array_obj::Ptr{Cvoid}) = begin
        BSQP = libblockSQP2[]
        nVar = ccall(@dlsym(BSQP, "Condenser_nVar"), Cint, (Ptr{Cvoid},), Condenser_obj)
        nCon = ccall(@dlsym(BSQP, "Condenser_nCon"), Cint, (Ptr{Cvoid},), Condenser_obj)
        nBlocks = ccall(@dlsym(BSQP, "Condenser_nBlocks"), Cint, (Ptr{Cvoid},), Condenser_obj)
        
        new_grad_obj = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), nVar, Cint(1))
        new_constr_jac = ccall(@dlsym(BSQP, "create_Sparse_Matrix_default"), Ptr{Cvoid}, ())
        new_hess = ccall(@dlsym(BSQP, "create_SymMatrix_array"), Ptr{Cvoid}, (Cint,), nBlocks)
        for i = Cint(1):nBlocks
            ccall(@dlsym(BSQP, "SymMatrix_array_index_resize"), Cvoid, (Ptr{Cvoid}, Cint, Cint), new_hess, Cint(i - 1), ccall(@dlsym(BSQP, "hsize_array_get"), Cint, (Ptr{Cvoid}, Cint), new_hsize_array_obj, Cint(i - 1)))#Cint(arg_hsizes[i]))
        end
        new_lb_var = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), nVar, Cint(1));
        new_ub_var = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), nVar, Cint(1));
        new_lb_con = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), nCon, Cint(1));
        new_ub_con = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), nCon, Cint(1));
        
        condensed_nVar = ccall(@dlsym(BSQP, "Condenser_condensed_nVar"), Cint, (Ptr{Cvoid},), Condenser_obj)
        condensed_nCon = ccall(@dlsym(BSQP, "Condenser_condensed_nCon"), Cint, (Ptr{Cvoid},), Condenser_obj)
        condensed_nBlocks = ccall(@dlsym(BSQP, "Condenser_condensed_nBlocks"), Cint, (Ptr{Cvoid},), Condenser_obj)
        
        new_condensed_grad_obj = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), condensed_nVar, Cint(1))
        new_condensed_constr_jac = ccall(@dlsym(BSQP, "create_Sparse_Matrix_default"), Ptr{Cvoid}, ())
        new_condensed_hess = ccall(@dlsym(BSQP, "create_SymMatrix_array"), Ptr{Cvoid}, (Cint,), condensed_nBlocks)
        new_condensed_lb_var = ccall(@dlsym(BSQP, "create_Matrix_default"), Ptr{Cvoid}, ());
        new_condensed_ub_var = ccall(@dlsym(BSQP, "create_Matrix_default"), Ptr{Cvoid}, ());
        new_condensed_lb_con = ccall(@dlsym(BSQP, "create_Matrix_default"), Ptr{Cvoid}, ());
        new_condensed_ub_con = ccall(@dlsym(BSQP, "create_Matrix_default"), Ptr{Cvoid}, ());
        
        new_xi_cond = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), condensed_nVar, Cint(1))
        new_lambda_cond = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), condensed_nVar + condensed_nCon, Cint(1))
        
        new_xi_rest = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), nVar, Cint(1))
        new_lambda_rest = ccall(@dlsym(BSQP, "create_Matrix"), Ptr{Cvoid}, (Cint, Cint), nVar + nCon, Cint(1))
        
        new_Condenser = new(new_vblock_array_obj, new_cblock_array_obj, new_hsize_array_obj, new_target_array_obj,
                            Condenser_obj,
                            new_grad_obj, new_constr_jac, new_hess, new_lb_var, new_ub_var, new_lb_con, new_ub_con,
                            new_condensed_grad_obj, new_condensed_constr_jac, new_condensed_hess, new_condensed_lb_var, new_condensed_ub_var, new_condensed_lb_con, new_condensed_ub_con,
                            new_xi_cond, new_lambda_cond,
                            new_xi_rest, new_lambda_rest
                            )
        
        function Condenser_finalizer!(J_cond::Condenser)
            BSQP = libblockSQP2[]
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_lambda_rest)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_xi_rest)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_lambda_cond)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_xi_cond)

            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_condensed_ub_con)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_condensed_lb_con)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_condensed_ub_var)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_condensed_lb_var)
            ccall(@dlsym(BSQP, "delete_SymMatrix_array"), Cvoid, (Ptr{Cvoid},), J_cond.SymMatrix_array_condensed_hess)
            ccall(@dlsym(BSQP, "delete_Sparse_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Sparse_Matrix_condensed_constr_jac)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_condensed_grad_obj)

            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_ub_con)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_lb_con)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_ub_var)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_lb_var)
            ccall(@dlsym(BSQP, "delete_SymMatrix_array"), Cvoid, (Ptr{Cvoid},), J_cond.SymMatrix_array_hess)
            ccall(@dlsym(BSQP, "delete_Sparse_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Sparse_Matrix_constr_jac)
            ccall(@dlsym(BSQP, "delete_Matrix"), Cvoid, (Ptr{Cvoid},), J_cond.Matrix_grad_obj)

            ccall(@dlsym(BSQP, "delete_Condenser"), Cvoid, (Ptr{Cvoid},), J_cond.Condenser_obj)

            ccall(@dlsym(BSQP, "delete_target_array"), Cvoid, (Ptr{Cvoid},), J_cond.target_array_obj)
            ccall(@dlsym(BSQP, "delete_hsize_array"), Cvoid, (Ptr{Cvoid},), J_cond.hsize_array_obj)
            ccall(@dlsym(BSQP, "delete_cblock_array"), Cvoid, (Ptr{Cvoid},), J_cond.cblock_array_obj)
            ccall(@dlsym(BSQP, "delete_vblock_array"), Cvoid, (Ptr{Cvoid},), J_cond.vblock_array_obj)
        end
        finalizer(Condenser_finalizer!, new_Condenser)
    end
end

Condenser(::Nothing) = nothing

function create_array_objects(arg_vblocks::Vector{vblock}, arg_cblocks::Vector{cblock}, arg_hsizes::Vector{INT_T}, arg_targets::Vector{condensing_target}) where INT_T <: Integer
    BSQP = libblockSQP2[]
    new_vblock_array_obj = ccall(@dlsym(BSQP, "create_vblock_array"), Ptr{Cvoid}, (Cint,), Cint(length(arg_vblocks)))
    for i = 1:length(arg_vblocks)
        ccall(@dlsym(BSQP, "vblock_array_set"), Cvoid, (Ptr{Cvoid}, Cint, Cint, Cchar, Cchar), new_vblock_array_obj, Cint(i - 1), Cint(arg_vblocks[i].size), Cchar(arg_vblocks[i].dependent), Cchar(arg_vblocks[i].bounds_implicit))
    end
    new_cblock_array_obj = ccall(@dlsym(BSQP, "create_cblock_array"), Ptr{Cvoid}, (Cint,), Cint(length(arg_cblocks)))
    for i = 1:length(arg_cblocks)
        ccall(@dlsym(BSQP, "cblock_array_set"), Cvoid, (Ptr{Cvoid}, Cint, Cint), new_cblock_array_obj, Cint(i - 1), Cint(arg_cblocks[i].size))
    end
    new_hsize_array_obj = ccall(@dlsym(BSQP, "create_hsize_array"), Ptr{Cvoid}, (Cint,), Cint(length(arg_hsizes)))
    for i = 1:length(arg_hsizes)
        ccall(@dlsym(BSQP, "hsize_array_set"), Cvoid, (Ptr{Cvoid}, Cint, Cint), new_hsize_array_obj, Cint(i - 1), Cint(arg_hsizes[i]))
    end
    new_target_array_obj = ccall(@dlsym(BSQP, "create_target_array"), Ptr{Cvoid}, (Cint,), Cint(length(arg_targets)))
    for i = 1:length(arg_targets)
        ccall(@dlsym(BSQP, "target_array_set"), Cvoid, (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Cint), new_target_array_obj, Cint(i - 1), Cint(arg_targets[i].n_stages), Cint(arg_targets[i].vblock_start), Cint(arg_targets[i].vblock_end), Cint(arg_targets[i].cblock_start), Cint(arg_targets[i].cblock_end))
    end
    return new_vblock_array_obj, new_cblock_array_obj, new_hsize_array_obj, new_target_array_obj
end

function print_info(J_cond::Condenser)
    BSQP = libblockSQP2[]
    ccall(@dlsym(BSQP, "Condenser_print_info"), Cvoid, (Ptr{Cvoid},), J_cond.Condenser_obj)
end

function condensed_nBlocks(J_cond::Condenser)
    BSQP = libblockSQP2[]
    return ccall(@dlsym(BSQP, "Condenser_condensed_nBlocks"), Cint, (Ptr{Cvoid},), J_cond.Condenser_obj)
end

"""
    full_condense!(condenser, grad_obj, constr_jac, hess, lb_var, ub_var, lb_con, ub_con)

Condense the quadratic subproblem and return its gradient, constraint Jacobian,
Hessian blocks, and bounds. Both Jacobians use Julia's one-based
`SparseMatrixCSC` format. The returned Jacobian owns its storage.
"""
function full_condense!(J_cond::Condenser, grad_obj::Vector{Float64}, constr_jac::SparseMatrixCSC{<:AbstractFloat}, hess::Vector{Matrix{Float64}}, lb_var::Vector{Float64}, ub_var::Vector{Float64}, lb_con::Vector{Float64}, ub_con::Vector{Float64})
    BSQP = libblockSQP2[]
    cond = J_cond.Condenser_obj
    
    nVar = ccall(@dlsym(BSQP, "Condenser_nVar"), Cint, (Ptr{Cvoid},), cond)
    nCon = ccall(@dlsym(BSQP, "Condenser_nCon"), Cint, (Ptr{Cvoid},), cond)
    size(constr_jac) == (nCon, nVar) ||
        throw(DimensionMismatch("Expected a constraint Jacobian of size ($nCon, $nVar), got $(size(constr_jac))."))
    
    unsafe_wrap(Vector{Cdouble}, 
                ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_grad_obj), 
                Cint(nVar);
                own = false
                )[:] = grad_obj
    
    GC.@preserve J_cond copy_to_native_sparse!(J_cond.Sparse_Matrix_constr_jac, constr_jac)

    nBlocks = ccall(@dlsym(BSQP, "Condenser_nBlocks"), Cint, (Ptr{Cvoid},), cond)
    hsizes = unsafe_wrap(Vector{Cint}, 
                         ccall(@dlsym(BSQP, "Condenser_hsizes"), Ptr{Cint}, (Ptr{Cvoid},), cond), 
                         nBlocks; 
                         own = false)
    for i = Cint(1):nBlocks
        hsize = hsizes[i]
        hessblock_data = unsafe_wrap(Vector{Cdouble}, 
                                     ccall(@dlsym(BSQP, "SymMatrix_array_index_array"), Ptr{Cdouble}, (Ptr{Cvoid}, Cint), J_cond.SymMatrix_array_hess, Cint(i - 1)), 
                                     Cint((hsize*(hsize + 1))//2);
                                     own = false)
        full_to_lower!(hessblock_data, reshape(hess[i], Int64(hsize^2)), hsize)
    end
    
    unsafe_wrap(Vector{Cdouble},
                ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_lb_var),
                nVar;
                own = false
                )[:] = lb_var
    
    unsafe_wrap(Vector{Cdouble},
                ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_ub_var),
                nVar;
                own = false
                )[:] = ub_var
    
    unsafe_wrap(Vector{Cdouble},
                ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_lb_con),
                nCon;
                own = false
                )[:] = lb_con
    
    unsafe_wrap(Vector{Cdouble},
                ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_ub_con),
                nCon;
                own = false
                )[:] = ub_con
    
    full_condense_error = ccall(@dlsym(BSQP, "Condenser_full_condense"), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
                cond, 
                J_cond.Matrix_grad_obj, J_cond.Sparse_Matrix_constr_jac, J_cond.SymMatrix_array_hess, J_cond.Matrix_lb_var, J_cond.Matrix_ub_var, J_cond.Matrix_lb_con, J_cond.Matrix_ub_con,
                J_cond.Matrix_condensed_grad_obj, J_cond.Sparse_Matrix_condensed_constr_jac, J_cond.SymMatrix_array_condensed_hess, J_cond.Matrix_condensed_lb_var, J_cond.Matrix_condensed_ub_var, J_cond.Matrix_condensed_lb_con, J_cond.Matrix_condensed_ub_con
          )
    if full_condense_error > 0
        error(unsafe_string(ccall(@dlsym(BSQP, "get_error_message"), Ptr{Cchar}, ())))
    end

    condensed_constr_jac = GC.@preserve J_cond copy_from_native_sparse(J_cond.Sparse_Matrix_condensed_constr_jac)
    condensed_nCon, condensed_nVar = size(condensed_constr_jac)
    
    condensed_grad_obj = Vector{Cdouble}(undef, condensed_nVar)
    condensed_grad_obj[:] = unsafe_wrap(Vector{Cdouble},
                                        ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_condensed_grad_obj),
                                        condensed_nVar;
                                        own = false
                                        )
    
    condensed_nBlocks = ccall(@dlsym(BSQP, "Condenser_condensed_nBlocks"), Cint, (Ptr{Cvoid},), cond)
    condensed_hsizes = unsafe_wrap(Vector{Cint}, 
                                   ccall(@dlsym(BSQP, "Condenser_condensed_hsizes"), Ptr{Cint}, (Ptr{Cvoid},), cond),
                                   condensed_nBlocks;
                                   own = false)
    
    condensed_hess = Vector{Matrix{Cdouble}}(undef, condensed_nBlocks)
    for i = 1:condensed_nBlocks
        condensed_hsize = condensed_hsizes[i]
        condensed_hess[i] = Matrix{Float64}(undef, condensed_hsize, condensed_hsize)
        condensed_hessblock_data = unsafe_wrap(Vector{Cdouble},
                                               ccall(@dlsym(BSQP, "SymMatrix_array_index_array"), Ptr{Cdouble}, (Ptr{Cvoid}, Cint), J_cond.SymMatrix_array_condensed_hess, Cint(i - 1)),
                                               Cint((condensed_hsize*(condensed_hsize + 1)) // 2);
                                               own = false
                                               )
        lower_to_full!(reshape(condensed_hess[i], Int64(condensed_hsize^2)), condensed_hessblock_data, condensed_hsize)
    end
    
    condensed_lb_var = Vector{Cdouble}(undef, condensed_nVar)
    condensed_ub_var = Vector{Cdouble}(undef, condensed_nVar)
    condensed_lb_con = Vector{Cdouble}(undef, condensed_nCon)
    condensed_ub_con = Vector{Cdouble}(undef, condensed_nCon)
    condensed_lb_var[:] = unsafe_wrap(Vector{Cdouble},
                                      ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_condensed_lb_var),
                                      condensed_nVar;
                                      own = false
                                      )
    condensed_ub_var[:] = unsafe_wrap(Vector{Cdouble},
                                      ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_condensed_ub_var),
                                      condensed_nVar;
                                      own = false
                                      )
    condensed_lb_con[:] = unsafe_wrap(Vector{Cdouble},
                                      ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_condensed_lb_con),
                                      condensed_nCon;
                                      own = false
                                      )
    condensed_ub_con[:] = unsafe_wrap(Vector{Cdouble},
                                      ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_condensed_ub_con),
                                      condensed_nCon;
                                      own = false
                                      )
    return condensed_grad_obj, condensed_constr_jac, condensed_hess, condensed_lb_var, condensed_ub_var, condensed_lb_con, condensed_ub_con
end

function recover_var_mult(J_cond::Condenser, xi_cond::Array{Float64, 1}, lambda_cond::Array{Float64, 1})
    BSQP = libblockSQP2[]
    cond = J_cond.Condenser_obj
    
    nVar = ccall(@dlsym(BSQP, "Condenser_nVar"), Cint, (Ptr{Cvoid},), cond)
    nCon = ccall(@dlsym(BSQP, "Condenser_nCon"), Cint, (Ptr{Cvoid},), cond)
    condensed_nVar = ccall(@dlsym(BSQP, "Condenser_condensed_nVar"), Cint, (Ptr{Cvoid},), cond)
    condensed_nCon = ccall(@dlsym(BSQP, "Condenser_condensed_nCon"), Cint, (Ptr{Cvoid},), cond)
    
    unsafe_wrap(Vector{Cdouble},
                ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_xi_cond),
                condensed_nVar;
                own = false
                )[:] = xi_cond
    unsafe_wrap(Vector{Cdouble},
                ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_lambda_cond),
                condensed_nVar + condensed_nCon;
                own = false
                )[:] = lambda_cond
    
    ccall(@dlsym(BSQP, "Condenser_recover_var_mult"), Cvoid, 
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), 
        cond, J_cond.Matrix_xi_cond, J_cond.Matrix_lambda_cond, J_cond.Matrix_xi_rest, J_cond.Matrix_lambda_rest)
    
    xi_rest = Vector{Cdouble}(undef, nVar)
    lambda_rest = Vector{Cdouble}(undef, nVar + nCon)
    xi_rest[:] = unsafe_wrap(Vector{Cdouble},
                             ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_xi_rest),
                             nVar;
                             own = false
                             )
    lambda_rest[:] = unsafe_wrap(Vector{Cdouble},
                                 ccall(@dlsym(BSQP, "Matrix_array"), Ptr{Cdouble}, (Ptr{Cvoid},), J_cond.Matrix_lambda_rest),
                                 nVar + nCon;
                                 own = false
                                 )
    return xi_rest, lambda_rest
end

function PartialCondenser(arg_vblocks::Vector{vblock}, arg_cblocks::Vector{cblock}, arg_hsizes::Vector{INT_T}, arg_targets::Vector{condensing_target}, arg_N_pcond::INT_T, arg_dep_bounds::INT_T = 1) where INT_T <: Integer
    BSQP = libblockSQP2[]
    
    new_vblock_array_obj, new_cblock_array_obj, new_hsize_array_obj, new_target_array_obj = create_array_objects(arg_vblocks, arg_cblocks, arg_hsizes, arg_targets)
    
    Condenser_obj = ccall(@dlsym(BSQP, "create_PartialCondenser"), Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Ptr{Cvoid}, Cint, Ptr{Cvoid}, Cint, Ptr{Cvoid}, Cint, Cint, Cint), new_vblock_array_obj, Cint(length(arg_vblocks)), new_cblock_array_obj, Cint(length(arg_cblocks)), new_hsize_array_obj, Cint(length(arg_hsizes)), new_target_array_obj, Cint(length(arg_targets)), Cint(arg_N_pcond), Cint(arg_dep_bounds))
    if Condenser_obj == C_NULL
        ccall(@dlsym(BSQP, "delete_target_array"), Cvoid, (Ptr{Cvoid},), J_cond.target_array_obj)
        ccall(@dlsym(BSQP, "delete_hsize_array"), Cvoid, (Ptr{Cvoid},), J_cond.hsize_array_obj)
        ccall(@dlsym(BSQP, "delete_cblock_array"), Cvoid, (Ptr{Cvoid},), J_cond.cblock_array_obj)
        ccall(@dlsym(BSQP, "delete_vblock_array"), Cvoid, (Ptr{Cvoid},), J_cond.vblock_array_obj)
        error(unsafe_string(ccall(@dlsym(BSQP, "get_error_message"), Ptr{Cchar}, ())))
    end
    return Condenser(Condenser_obj, new_vblock_array_obj, new_cblock_array_obj, new_hsize_array_obj, new_target_array_obj)
end
