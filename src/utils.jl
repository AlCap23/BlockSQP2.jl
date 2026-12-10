function lower_to_full!(arr1::Vector{FLOAT_T_1}, arr2::Vector{FLOAT_T_2}, n::Integer) where {FLOAT_T_1 <: AbstractFloat, FLOAT_T_2 <: AbstractFloat}
    for i in 1:n
        for j in 0:(i - 1)
            arr1[i + j * n] = arr2[i + j * n - Int64((j * (j + 1)) // 2)]
        end
    end

    for i in 1:n
        for j in i:(n - 1)
            arr1[i + j * n] = arr2[(j + 1) + (i - 1) * n - Int64(((i - 1) * i) // 2)]
        end
    end
    return
end

function full_to_lower!(arr1::Vector{FLOAT_T_1}, arr2::Vector{FLOAT_T_2}, n::Integer) where {FLOAT_T_1 <: AbstractFloat, FLOAT_T_2 <: AbstractFloat}
    for i in 1:n
        for j in 0:(i - 1)
            arr1[i + j * n - Int64((j * (j + 1)) // 2)] = arr2[i + j * n]
        end
    end
    return
end

# These views borrow the native matrix's storage until it is resized or freed.
function native_sparse_buffers(matrix::Ptr{Cvoid}, ncolumns::Integer, nstored::Integer)
    BSQP = libblockSQP2[]
    values = unsafe_wrap(
        Vector{Cdouble},
        ccall(@dlsym(BSQP, "Sparse_Matrix_nz"), Ptr{Cdouble}, (Ptr{Cvoid},), matrix), nstored
    )
    rows = unsafe_wrap(
        Vector{Cint},
        ccall(@dlsym(BSQP, "Sparse_Matrix_row"), Ptr{Cint}, (Ptr{Cvoid},), matrix), nstored
    )
    columns = unsafe_wrap(
        Vector{Cint},
        ccall(@dlsym(BSQP, "Sparse_Matrix_colind"), Ptr{Cint}, (Ptr{Cvoid},), matrix), Int(ncolumns) + 1
    )
    return values, rows, columns
end

"""Resize a caller-owned native sparse matrix and copy a Julia CSC matrix into it."""
function copy_to_native_sparse!(matrix::Ptr{Cvoid}, source::SparseMatrixCSC{<:AbstractFloat})
    BSQP = libblockSQP2[]
    nrows, ncolumns = size(source)
    nstored = nnz(source)
    ccall(
        @dlsym(BSQP, "Sparse_Matrix_set_structure"), Cvoid,
        (Ptr{Cvoid}, Cint, Cint, Cint), matrix, nrows, ncolumns, nstored
    )
    values, rows, columns = native_sparse_buffers(matrix, ncolumns, nstored)
    copyto!(values, 1, nonzeros(source), 1, nstored)
    rows .= view(rowvals(source), 1:nstored) .- 1
    columns .= SparseArrays.getcolptr(source) .- 1
    return nothing
end

"""Copy a native sparse matrix into an owning Julia CSC matrix."""
function copy_from_native_sparse(matrix::Ptr{Cvoid})
    BSQP = libblockSQP2[]
    nrows = ccall(@dlsym(BSQP, "Sparse_Matrix_m"), Cint, (Ptr{Cvoid},), matrix)
    ncolumns = ccall(@dlsym(BSQP, "Sparse_Matrix_n"), Cint, (Ptr{Cvoid},), matrix)
    nstored = ccall(@dlsym(BSQP, "Sparse_Matrix_nnz"), Cint, (Ptr{Cvoid},), matrix)
    values, rows, columns = native_sparse_buffers(matrix, ncolumns, nstored)
    return SparseMatrixCSC(Int(nrows), Int(ncolumns), Int.(columns) .+ 1, Int.(rows) .+ 1, copy(values))
end
