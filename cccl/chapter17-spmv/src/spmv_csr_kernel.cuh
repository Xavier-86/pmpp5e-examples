// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp"          // span_in
#include "sparse_matrix/types.hpp" // csr_matrix_view_t

inline void spmv_csr_cpu(const csr_matrix_view_t& csr_matrix, span_in<float> x, span_out<float> y) {
    for (int row = 0; row < csr_matrix.num_rows; ++row) {
        float sum = 0.0f;
        for (auto i = csr_matrix.row_offsets[row]; i < csr_matrix.row_offsets[row + 1]; ++i) {
            auto col    = csr_matrix.columns[i];
            auto value  = csr_matrix.values[i];
            sum        += x[col] * value;
        }
        y[row] = sum;
    }
}

__global__
void spmv_csr_kernel(csr_matrix_view_t csr_matrix, span_in<float> x, span_out<float> y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < csr_matrix.num_rows) {
        float sum = 0.0f;
        for (auto i = csr_matrix.row_offsets[row]; i < csr_matrix.row_offsets[row + 1]; ++i) {
            auto col    = csr_matrix.columns[i];
            auto value  = csr_matrix.values[i];
            sum        += x[col] * value;
        }
        y[row] = sum;
    }
}
