// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "mdspan_utils.hpp"

inline constexpr int TileDim = 32;

//-------------------------------------------------------------------------------------------------
// CPU matrix multiplication with tiling

template <typename T_in, typename T_out, typename E, typename L, typename A_in, typename A_out>
void matrix_multiplication_cpu(cuda::std::mdspan<T_in, E, L, A_in>   A,
                               cuda::std::mdspan<T_in, E, L, A_in>   B,
                               cuda::std::mdspan<T_out, E, L, A_out> C) {
    auto N = A.extent(0);
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < N; ++col) {
            float sum = 0.0f;
            for (int i = 0; i < N; ++i) {
                sum += A(row, i) * B(i, col);
            }
            C(row, col) += sum;
        }
    }
}

inline void matrix_multiplication_tiling_cpu(mdspan_2D_in<float>  A,
                                             mdspan_2D_in<float>  B,
                                             mdspan_2D_out<float> C) {
    auto slice = [](int tile_pos) { return slice_t{tile_pos, tile_pos + TileDim}; };
    auto N     = A.extent(0);
    for (int row_tile_pos = 0; row_tile_pos < N; row_tile_pos += TileDim) {
        for (int col_tile_pos = 0; col_tile_pos < N; col_tile_pos += TileDim) {
            for (int i_tile_pos = 0; i_tile_pos < N; i_tile_pos += TileDim) {
                auto A_tile_pos = cuda::std::submdspan(A, slice(row_tile_pos), slice(i_tile_pos));
                auto B_tile_pos = cuda::std::submdspan(B, slice(i_tile_pos), slice(col_tile_pos));
                auto C_tile_pos = cuda::std::submdspan(C, slice(row_tile_pos), slice(col_tile_pos));
                matrix_multiplication_cpu(A_tile_pos, B_tile_pos, C_tile_pos);
            }
        }
    }
}

//-------------------------------------------------------------------------------------------------
// GPU matrix multiplication (baseline)

__global__
void matrix_multiplication_kernel(mdspan_2D_in<float>  A,
                                  mdspan_2D_in<float>  B,
                                  mdspan_2D_out<float> C) {
    int  row = blockIdx.y * blockDim.y + threadIdx.y;
    int  col = blockIdx.x * blockDim.x + threadIdx.x;
    auto N   = A.extent(0);
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += A(row, i) * B(i, col);
        }
        C(row, col) = sum;
    }
}

//-------------------------------------------------------------------------------------------------
// GPU matrix multiplication with tiling

__global__
void matrix_multiplication_tiling_kernel(mdspan_2D_in<float>  A,
                                         mdspan_2D_in<float>  B,
                                         mdspan_2D_out<float> C) {
    __shared__ float A_smem[TileDim][TileDim];
    __shared__ float B_smem[TileDim][TileDim];
    int              row = blockIdx.y * blockDim.y + threadIdx.y;
    int              col = blockIdx.x * blockDim.x + threadIdx.x;
    float            sum = 0.0f;
    auto             N   = A.extent(0);
    for (int tile_pos = 0; tile_pos < N; tile_pos += TileDim) {
        // Load tile to shared memory
        A_smem[threadIdx.y][threadIdx.x] = A(row, tile_pos + threadIdx.x);
        B_smem[threadIdx.y][threadIdx.x] = B(tile_pos + threadIdx.y, col);
        __syncthreads();
        // Compute with tile
        for (int i = 0; i < TileDim; ++i) {
            sum += A_smem[threadIdx.y][i] * B_smem[i][threadIdx.x];
        }
        __syncthreads();
    }
    C(row, col) = sum;
}
