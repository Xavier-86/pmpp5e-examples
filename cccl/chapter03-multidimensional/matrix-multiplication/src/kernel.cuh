// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "mdspan_utils.hpp" // cuda::std::mdspan

inline void
matrix_multiplication_cpu(mdspan_2D_in<float> A, mdspan_2D_in<float> B, mdspan_2D_out<float> C) {
    auto N = A.extent(0);
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < N; ++col) {
            float sum{0};
            for (int i = 0; i < N; ++i) {
                sum += A(row, i) * B(i, col);
            }
            C(row, col) = sum;
        }
    }
}

__global__
void matrix_multiplication_kernel(mdspan_2D_in<float>  A,
                                  mdspan_2D_in<float>  B,
                                  mdspan_2D_out<float> C) {
    int  row = blockIdx.y * blockDim.y + threadIdx.y;
    int  col = blockIdx.x * blockDim.x + threadIdx.x;
    auto N   = A.extent(0);
    if (row < N && col < N) {
        float sum{0};
        for (int i = 0; i < N; ++i) {
            sum += A(row, i) * B(i, col);
        }
        C(row, col) = sum;
    }
}
