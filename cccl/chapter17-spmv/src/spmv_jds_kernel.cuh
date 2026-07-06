// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp"          // span_in
#include "sparse_matrix/types.hpp" // jds_matrix_view_t

inline void spmv_jds_cpu(const jds_matrix_view_t& jds_matrix, span_in<float> x, span_out<float> y) {
    for (int row = 0; row < jds_matrix.num_rows; ++row) {
        float sum = 0.0f;
        for (int idx = 0; idx < jds_matrix.nnz_per_row[row]; ++idx) {
            auto i      = jds_matrix.iter_ptrs[idx] + row;
            auto col    = jds_matrix.columns[i];
            auto value  = jds_matrix.values[i];
            sum        += x[col] * value;
        }
        auto original_row = jds_matrix.row_permutation[row];
        y[original_row]   = sum;
    }
}

__global__
void spmv_jds_kernel(jds_matrix_view_t jds_matrix, span_in<float> x, span_out<float> y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < jds_matrix.num_rows) {
        float sum = 0.0f;
        for (int idx = 0; idx < jds_matrix.nnz_per_row[row]; ++idx) {
            auto i      = jds_matrix.iter_ptrs[idx] + row;
            auto col    = jds_matrix.columns[i];
            auto value  = jds_matrix.values[i];
            sum        += x[col] * value;
        }
        auto original_row = jds_matrix.row_permutation[row];
        y[original_row]   = sum;
    }
}
