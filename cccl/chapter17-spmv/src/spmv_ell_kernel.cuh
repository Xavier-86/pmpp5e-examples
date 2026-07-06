// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp"          // span_in
#include "sparse_matrix/types.hpp" // ell_matrix_view_t

inline void spmv_ell_cpu(const ell_matrix_view_t& ell_matrix, span_in<float> x, span_out<float> y) {
    for (int row = 0; row < ell_matrix.num_rows; ++row) {
        float sum = 0.0f;
        for (int idx = 0; idx < ell_matrix.nnz_per_row[row]; ++idx) {
            auto col    = ell_matrix.columns(row, idx);
            auto value  = ell_matrix.values(row, idx);
            sum        += x[col] * value;
        }
        y[row] = sum;
    }
}

__global__
void spmv_ell_kernel(ell_matrix_view_t ell_matrix, span_in<float> x, span_out<float> y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < ell_matrix.num_rows) {
        float sum = 0.0f;
        for (int idx = 0; idx < ell_matrix.nnz_per_row[row]; ++idx) {
            auto col    = ell_matrix.columns(row, idx);
            auto value  = ell_matrix.values(row, idx);
            sum        += x[col] * value;
        }
        y[row] = sum;
    }
}
