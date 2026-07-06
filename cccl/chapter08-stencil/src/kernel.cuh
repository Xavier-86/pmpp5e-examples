// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "mdspan_utils.hpp" //  mdspan_3D_in

inline constexpr float C0 = 0.4f;
inline constexpr float C1 = 0.1f;
inline constexpr float C2 = 0.1f;
inline constexpr float C3 = 0.1f;
inline constexpr float C4 = 0.1f;
inline constexpr float C5 = 0.1f;
inline constexpr float C6 = 0.1f;

using stencil_in_t        = mdspan_3D_in<float>;
using stencil_out_t       = mdspan_3D_out<float>;

inline void stencil_cpu(stencil_in_t in, stencil_out_t out) {
    auto N = in.extent(0);
    for (int i = 1; i < N - 1; ++i) {
        for (int j = 1; j < N - 1; ++j) {
            for (int k = 1; k < N - 1; ++k) {
                out(i, j, k) = C0 * in(i, j, k) +     //
                               C1 * in(i, j, k - 1) + //
                               C2 * in(i, j, k + 1) + //
                               C3 * in(i, j - 1, k) + //
                               C4 * in(i, j + 1, k) + //
                               C5 * in(i - 1, j, k) + //
                               C6 * in(i + 1, j, k);
            }
        }
    }
}

//------------------------------------------------------------------------------------------------
// STENCIL KERNEL (no shared memory)

__global__
void stencil_kernel(stencil_in_t in, stencil_out_t out) {
    int  i = blockIdx.z * blockDim.z + threadIdx.z;
    int  j = blockIdx.y * blockDim.y + threadIdx.y;
    int  k = blockIdx.x * blockDim.x + threadIdx.x;
    auto N = in.extent(0);
    if ((i >= 1 && i < N - 1) && (j >= 1 && j < N - 1) && (k >= 1 && k < N - 1)) {
        out(i, j, k) = C0 * in(i, j, k) +     //
                       C1 * in(i, j, k - 1) + //
                       C2 * in(i, j, k + 1) + //
                       C3 * in(i, j - 1, k) + //
                       C4 * in(i, j + 1, k) + //
                       C5 * in(i - 1, j, k) + //
                       C6 * in(i + 1, j, k);
    }
}

//------------------------------------------------------------------------------------------------
// STENCIL KERNEL WITH SHARED MEMORY

inline constexpr int BlockDim   = 8;
inline constexpr int InTileDim  = BlockDim;
inline constexpr int OutTileDim = InTileDim - 2;

__global__
void stencil_smem_kernel(stencil_in_t in, stencil_out_t out) {
    __shared__ float in_smem[InTileDim][InTileDim][InTileDim];
    int              i = blockIdx.z * OutTileDim + threadIdx.z - 1;
    int              j = blockIdx.y * OutTileDim + threadIdx.y - 1;
    int              k = blockIdx.x * OutTileDim + threadIdx.x - 1;
    auto             N = in.extent(0);
    if (i >= 0 && i < N && j >= 0 && j < N && k >= 0 && k < N) {
        in_smem[threadIdx.z][threadIdx.y][threadIdx.x] = in(i, j, k);
    }
    __syncthreads();
    if (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) {
        if (threadIdx.z >= 1 && threadIdx.z < InTileDim - 1 && //
            threadIdx.y >= 1 && threadIdx.y < InTileDim - 1 && //
            threadIdx.x >= 1 && threadIdx.x < InTileDim - 1) {
            out(i, j, k) = C0 * in_smem[threadIdx.z][threadIdx.y][threadIdx.x] +
                           C1 * in_smem[threadIdx.z][threadIdx.y][threadIdx.x - 1] +
                           C2 * in_smem[threadIdx.z][threadIdx.y][threadIdx.x + 1] +
                           C3 * in_smem[threadIdx.z][threadIdx.y - 1][threadIdx.x] +
                           C4 * in_smem[threadIdx.z][threadIdx.y + 1][threadIdx.x] +
                           C5 * in_smem[threadIdx.z - 1][threadIdx.y][threadIdx.x] +
                           C6 * in_smem[threadIdx.z + 1][threadIdx.y][threadIdx.x];
        }
    }
}

//------------------------------------------------------------------------------------------------
// STENCIL KERNEL WITH SHARED MEMORY AND COARSENING

inline constexpr int BlockDimCoarse   = 32;
inline constexpr int InTileDimCoarse  = BlockDimCoarse;
inline constexpr int OutTileDimCoarse = InTileDimCoarse - 2;

__global__
void stencil_smem_coarsening_kernel(stencil_in_t in, stencil_out_t out) {
    __shared__ float input_prev_smem[InTileDimCoarse][InTileDimCoarse];
    __shared__ float input_current_smem[InTileDimCoarse][InTileDimCoarse];
    __shared__ float input_next_smem[InTileDimCoarse][InTileDimCoarse];
    int              i_start = blockIdx.z * OutTileDimCoarse;
    int              j       = blockIdx.y * OutTileDimCoarse + threadIdx.y - 1;
    int              k       = blockIdx.x * OutTileDimCoarse + threadIdx.x - 1;
    auto             N       = in.extent(0);
    if ((i_start - 1 >= 0 && i_start - 1 < N) && (j >= 0 && j < N) && (k >= 0 && k < N)) {
        input_prev_smem[threadIdx.y][threadIdx.x] = in(i_start - 1, j, k);
    }
    if ((i_start >= 0 && i_start < N) && (j >= 0 && j < N) && (k >= 0 && k < N)) {
        input_current_smem[threadIdx.y][threadIdx.x] = in(i_start, j, k);
    }
    for (int i = i_start; i < i_start + OutTileDimCoarse; ++i) {
        // i + 1 >= 0 is always true when i >= i_start and i_start >= 0
        if ((i + 1 >= 0 && i + 1 < N) && (j >= 0 && j < N) && (k >= 0 && k < N)) {
            input_next_smem[threadIdx.y][threadIdx.x] = in(i + 1, j, k);
        }
        __syncthreads();
        if ((i >= 1 && i < N - 1) && (j >= 1 && j < N - 1) && (k >= 1 && k < N - 1)) {
            if (threadIdx.y >= 1 && threadIdx.y < InTileDimCoarse - 1 && //
                threadIdx.x >= 1 && threadIdx.x < InTileDimCoarse - 1) {
                out(i, j, k) = C0 * input_current_smem[threadIdx.y][threadIdx.x] +
                               C1 * input_current_smem[threadIdx.y][threadIdx.x - 1] +
                               C2 * input_current_smem[threadIdx.y][threadIdx.x + 1] +
                               C3 * input_current_smem[threadIdx.y + 1][threadIdx.x] +
                               C4 * input_current_smem[threadIdx.y - 1][threadIdx.x] +
                               C5 * input_prev_smem[threadIdx.y][threadIdx.x] +
                               C6 * input_next_smem[threadIdx.y][threadIdx.x];
            }
        }
        __syncthreads();
        input_prev_smem[threadIdx.y][threadIdx.x]    = input_current_smem[threadIdx.y][threadIdx.x];
        input_current_smem[threadIdx.y][threadIdx.x] = input_next_smem[threadIdx.y][threadIdx.x];
    }
}

//------------------------------------------------------------------------------------------------
// STENCIL KERNEL WITH SHARED MEMORY AND REGISTER COARSENING

__global__
void stencil_smem_reg_coarsening_kernel(stencil_in_t in, stencil_out_t out) {
    __shared__ float input_current_smem[InTileDimCoarse][InTileDimCoarse];
    int              start = blockIdx.z * OutTileDimCoarse;
    int              j     = blockIdx.y * OutTileDimCoarse + threadIdx.y - 1;
    int              k     = blockIdx.x * OutTileDimCoarse + threadIdx.x - 1;
    auto             N     = in.extent(0);
    float            input_prev;
    float            input_next;
    if ((start - 1 >= 0 && start - 1 < N) && (j >= 0 && j < N) && (k >= 0 && k < N)) {
        input_prev = in(start - 1, j, k);
    }
    if ((start >= 0 && start < N) && (j >= 0 && j < N) && (k >= 0 && k < N)) {
        input_current_smem[threadIdx.y][threadIdx.x] = in(start, j, k);
    }
    for (auto i = start; i < start + OutTileDimCoarse; ++i) {
        if ((i + 1 >= 0 && i + 1 < N) && (j >= 0 && j < N) && (k >= 0 && k < N)) {
            input_next = in(i + 1, j, k);
        }
        __syncthreads();
        if ((i >= 1 && i < N - 1) && (j >= 1 && j < N - 1) && (k >= 1 && k < N - 1)) {
            if (threadIdx.y >= 1 && threadIdx.y < InTileDimCoarse - 1 && //
                threadIdx.x >= 1 && threadIdx.x < InTileDimCoarse - 1) {
                out(i, j, k) = C0 * input_current_smem[threadIdx.y][threadIdx.x] +
                               C1 * input_current_smem[threadIdx.y][threadIdx.x - 1] +
                               C2 * input_current_smem[threadIdx.y][threadIdx.x + 1] +
                               C3 * input_current_smem[threadIdx.y + 1][threadIdx.x] +
                               C4 * input_current_smem[threadIdx.y - 1][threadIdx.x] +
                               C5 * input_prev + //
                               C6 * input_next;
            }
        }
        __syncthreads();
        input_prev                                   = input_current_smem[threadIdx.y][threadIdx.x];
        input_current_smem[threadIdx.y][threadIdx.x] = input_next;
    }
}
