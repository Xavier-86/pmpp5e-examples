// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan
//                         Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "kernel_utils.cuh" // WarpSize, warp_id, lane_id
#include "mdspan_utils.hpp" // mdspan types

#include <cub/cub.cuh>         // cub::WarpReduce
#include <cuda/cmath>          // cuda::ceil_div
#include <cuda/std/cassert>    // assert
#include <cuda/std/functional> // cuda::maximum
#include <cuda/std/limits>     // cuda::std::numeric_limits
#include <cuda/warp>           // cuda::device::warp_shuffle_idx

// Online softmax: When new max m' > m, scale previous sum L by exp(m - m')
// L_new = L_old * exp(m_old - m_new) + sum(exp(S - m_new)

namespace version1 {

//=================================================================================================
// Constants matching C-style implementation

inline constexpr int BlockDim      = 512;
inline constexpr int NumWarps      = BlockDim / WarpSize;  // 16
inline constexpr int TileSizeQ     = 32;                   // TileSizeQ - rows per Q tile
inline constexpr int TileSizeKV    = 32;                   // TileSizeKV - cols per KV tile
inline constexpr int D             = 128;                  // head dimension
inline constexpr int TileSizeQWarp = TileSizeQ / NumWarps; // 2 - rows per warp
inline constexpr int D_size        = D / WarpSize;         // 4 - D elements per thread
inline constexpr int LogNumBanks   = 5;

//=================================================================================================
// Device helper functions

__device__ __forceinline__
float warp_reduce_max(float value) {
    using WarpReduce  = cub::WarpReduce<float, WarpSize>;
    using TempStorage = typename WarpReduce::TempStorage;
    __shared__ TempStorage temp_storage[NumWarps];
    auto                   lane0_max = WarpReduce{temp_storage[warp_id()]}.Max(value);
    return cuda::device::warp_shuffle_idx(lane0_max, 0);
}

__device__ __forceinline__
float warp_reduce_sum(float value) {
    using WarpReduce  = cub::WarpReduce<float, WarpSize>;
    using TempStorage = typename WarpReduce::TempStorage;
    __shared__ TempStorage temp_storage[NumWarps];
    auto                   lane0_sum = WarpReduce{temp_storage[warp_id()]}.Sum(value);
    return cuda::device::warp_shuffle_idx(lane0_sum, 0);
}

// Load Q_i to registers (each warp loads its portion)
template <typename QType>
__device__ __forceinline__
void load_Q(mdspan_2D_in<float> Q, QType Q_i, int tile_q) {
    auto                row_start = TileSizeQ * tile_q + TileSizeQWarp * warp_id();
    mdspan_2D_in<float> Q1(&Q(row_start, 0), TileSizeQWarp, Q.extent(1));
    #pragma unroll
    for (int i = 0; i < TileSizeQWarp; i++) {
        int col = 0;
        #pragma unroll
        for (int j = lane_id(); j < D; j += WarpSize) {
            Q_i(i, col++) = Q1(i, j);
        }
    }
}

// Load K^T and V to shared memory
template <typename KTType, typename VType>
__device__ __forceinline__
void load_KT_and_V(mdspan_2D_in<float> K,
                   mdspan_2D_in<float> V,
                   KTType              KT_smem,
                   VType               V_smem,
                   int                 tile_kv) {
    #pragma unroll
    for (int i = 0; i < TileSizeKV; i++) {
        int k_row = TileSizeKV * tile_kv + i;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            KT_smem(d, i) = K(k_row, d); // K^T: store transposed
            V_smem(i, d)  = V(k_row, d);
        }
    }
}

// Compute S_ij (attention scores) with causal masking and find maximum
template <typename QType, typename KTType, typename SType>
__device__ __forceinline__
float compute_S_and_max(QType  Q_i,
                        KTType KT_smem,
                        SType  S_smem,
                        int    tile_q,
                        int    tile_kv,
                        int    row_warp,
                        float  scaling) {
    constexpr auto neg_inf  = -cuda::std::numeric_limits<float>::infinity();
    auto           curr_max = neg_inf;
    for (int j = lane_id(); j < TileSizeKV; j += WarpSize) {
        float S_ij = 0.0f;
        #pragma unroll
        for (int d = 0; d < D; d++) {
            // Broadcast Q value from the lane that owns it
            // d % WarpSize is not required because warp shuffle already performs the operation
            float q  = cuda::device::warp_shuffle_idx(Q_i(row_warp, d / WarpSize), d);
            S_ij    += q * KT_smem(d, j);
        }
        // Apply causal mask
        int s_row        = TileSizeQWarp * warp_id() + row_warp;
        int row          = TileSizeQ * tile_q + s_row;
        int col          = TileSizeKV * tile_kv + j;
        S_ij             = (row < col) ? neg_inf : scaling * S_ij;
        S_smem(s_row, j) = S_ij;
        curr_max         = cuda::std::max(curr_max, S_ij);
    }
    return warp_reduce_max(curr_max);
}

// Update m_i and L_i based on current maximum
__device__ __forceinline__
float update_m_and_L(cuda::std::span<float> m_i,
                     cuda::std::span<float> L_i,
                     float                  curr_max_warp,
                     int                    row_warp) {
    float last_m = m_i[row_warp];
    float L      = L_i[row_warp];
    if (m_i[row_warp] < curr_max_warp) {
        m_i[row_warp]  = curr_max_warp;
        L             *= cuda::std::exp(last_m - m_i[row_warp]);
    }
    L_i[row_warp] = L;
    return last_m;
}

// Compute P_ij (softmax probabilities) and update L_i
template <typename SType>
__device__ __forceinline__
void compute_P_and_update_L(SType                  S_smem,
                            cuda::std::span<float> m_i,
                            cuda::std::span<float> L_i,
                            int                    tile_q,
                            int                    tile_kv,
                            int                    row_warp) {
    float curr_sum = 0.0f;
    for (int jj = lane_id(); jj < TileSizeKV; jj += WarpSize) {
        int   row_pos = TileSizeQWarp * warp_id() + row_warp;
        int   row     = TileSizeQ * tile_q + row_pos;
        int   col     = TileSizeKV * tile_kv + jj;
        float P_ij    = (row < col) ? 0.0f : cuda::std::exp(S_smem(row_pos, jj) - m_i[row_warp]);
        S_smem(row_pos, jj)  = P_ij;
        curr_sum            += P_ij;
    }
    L_i[row_warp] += warp_reduce_sum(curr_sum);
}

// Compute O contribution and update O_i
template <typename SType, typename VType, typename OType>
__device__ __forceinline__
void compute_O(SType                  S_smem,
               VType                  V_smem,
               OType                  O_i,
               int                    row_warp,
               float                  last_m,
               cuda::std::span<float> m_i) {
    for (int dd = lane_id(), ddd = 0; dd < D; dd += WarpSize, ddd++) {
        O_i(row_warp, ddd) *= cuda::std::exp(last_m - m_i[row_warp]);
        float O_ij          = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < TileSizeKV; jj++) {
            O_ij += S_smem(TileSizeQWarp * warp_id() + row_warp, jj) * V_smem(jj, dd);
        }
        O_i(row_warp, ddd) += O_ij;
    }
}

// Store results to global memory
template <typename OType>
__device__ __forceinline__
void store_O(mdspan_2D_out<float>   O,
             mdspan_1D_out<float>   L,
             OType                  O_i,
             cuda::std::span<float> L_i,
             int                    tile_q,
             int                    N) {
    #pragma unroll
    for (int row_warp = 0; row_warp < TileSizeQWarp; row_warp++) {
        int row = TileSizeQ * tile_q + TileSizeQWarp * warp_id() + row_warp;
        #pragma unroll
        for (int d = 0; d < D_size; d++) {
            int col = d * WarpSize + lane_id();
            if (row < N && col < D) {
                O(row, col) = O_i(row_warp, d) / L_i[row_warp];
            }
        }
        if (lane_id() == 0 && row < N) {
            L(row) = L_i[row_warp];
        }
    }
}

//=================================================================================================
// Main kernel

__global__
void flashattention_forward_kernel(mdspan_2D_in<float>  Q,
                                   mdspan_2D_in<float>  K,
                                   mdspan_2D_in<float>  V,
                                   int                  N,
                                   int                  NumTilesKV,
                                   int                  NumTilesQ,
                                   float                scaling,
                                   mdspan_2D_out<float> O,
                                   mdspan_1D_out<float> L) {
    // Shared memory with bank conflict avoidance for K^T
    __shared__ float KT_smem1[D + 1][TileSizeKV];
    __shared__ float S_smem1[TileSizeQ][TileSizeKV];
    __shared__ float V_smem1[TileSizeKV][D];
    auto             KT_smem = to_mdspan(KT_smem1);
    auto             S_smem  = to_mdspan(S_smem1);
    auto             V_smem  = to_mdspan(V_smem1);

    // Grid-stride loop over Q tiles
    for (int tile_q = blockIdx.x; tile_q < NumTilesQ; tile_q += gridDim.x) {
        // Initialize O, L, and m in registers
        float O_i1[TileSizeQWarp][D_size] = {};
        auto  O_i                         = to_mdspan(O_i1);
        float L_i[TileSizeQWarp]          = {};
        float m_i[TileSizeQWarp];
        for (int i = 0; i < TileSizeQWarp; i++) {
            m_i[i] = -cuda::std::numeric_limits<float>::infinity();
        }
        // Load Q_i to registers
        float Q_i1[TileSizeQWarp][D_size];
        auto  Q_i = to_mdspan(Q_i1);
        load_Q(Q, Q_i, tile_q);

        // Loop over K/V tiles
        for (int tile_kv = 0; tile_kv < NumTilesKV; tile_kv++) {
            // Load K^T and V to shared memory
            load_KT_and_V(K, V, KT_smem, V_smem, tile_kv);
            __syncthreads();
// Process each row within the warp's portion
            #pragma unroll
            for (int row_warp = 0; row_warp < TileSizeQWarp; row_warp++) {
                // Compute S_ij = Q_i @ K^T with causal mask, find max
                float curr_max_warp = compute_S_and_max(Q_i, KT_smem, S_smem, tile_q, tile_kv,
                                                        row_warp, scaling);
                __syncwarp();
                // Update m_i and L_i based on current maximum
                float last_m = update_m_and_L(m_i, L_i, curr_max_warp, row_warp);
                // Compute P_ij = exp(S_ij - m_i), update L_i with sum
                compute_P_and_update_L(S_smem, m_i, L_i, tile_q, tile_kv, row_warp);
                // Compute O contribution
                compute_O(S_smem, V_smem, O_i, row_warp, last_m, m_i);
            }
            __syncthreads();
        }
        store_O(O, L, O_i, L_i, tile_q, N); // Store results to global memory
    }
}

//=================================================================================================
// Host function

inline void flash_attention_forward(mdspan_2D_in<float>  Q,
                                    mdspan_2D_in<float>  K,
                                    mdspan_2D_in<float>  V,
                                    mdspan_2D_out<float> O,
                                    mdspan_1D_out<float> L) {
    int   N             = Q.extent(0);
    int   d             = Q.extent(1);
    int   NumTilesKV    = cuda::ceil_div(N, TileSizeKV); // Number of K/V tiles
    int   NumTilesQ     = cuda::ceil_div(N, TileSizeQ);  // Number of Q tiles
    float softmax_scale = 1.0f / cuda::std::sqrt(static_cast<float>(d));
    assert(d == D);
    assert(N % WarpSize == 0);

    dim3 grid_dim(NumTilesQ);
    dim3 block_dim(BlockDim);
    flashattention_forward_kernel<<<grid_dim, block_dim>>>(Q, K, V, N, NumTilesKV, NumTilesQ,
                                                           softmax_scale, O, L);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

} // namespace version1
