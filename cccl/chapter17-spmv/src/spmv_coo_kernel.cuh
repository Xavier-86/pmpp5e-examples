// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp"          // span_in
#include "sparse_matrix/types.hpp" // coo_matrix_view_t

#include <cuda/atomic> // cuda::atomic_ref

inline void spmv_coo_cpu(const coo_matrix_view_t& coo_matrix, span_in<float> x, span_out<float> y) {
    for (int i = 0; i < coo_matrix.nnz; ++i) {
        auto row    = coo_matrix.rows[i];
        auto col    = coo_matrix.columns[i];
        auto value  = coo_matrix.values[i];
        y[row]     += x[col] * value;
    }
}

__global__
void spmv_coo_kernel(coo_matrix_view_t coo_matrix, span_in<float> x, span_out<float> y) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    int i              = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < coo_matrix.nnz) {
        auto row   = coo_matrix.rows[i];
        auto col   = coo_matrix.columns[i];
        auto value = coo_matrix.values[i];
        atomic_ref_t{y[row]}.fetch_add(x[col] * value, cuda::memory_order_relaxed);
    }
}
