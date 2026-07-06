// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp" // span_in

#include <cuda/std/algorithm> // cuda::std::max, cuda::std::min
#include <cuda/std/numeric>   // cuda::std::midpoint

__host__ __device__ __forceinline__
void     merge_sequential(span_in<float> A, span_in<float> B, span_out<float> C) {
    auto A_size = static_cast<int>(A.size());
    auto B_size = static_cast<int>(B.size());
    for (int k = 0, i = 0, j = 0; k < A_size + B_size; ++k) {
        if (j == B_size || (i < A_size && A[i] <= B[j])) {
            C[k] = A[i++];
        }
        else {
            C[k] = B[j++];
        }
    }
}

//-------------------------------------------------------------------------------------------------
// Merge (baseline)

__device__ __forceinline__
int co_rank(span_in<float> A, span_in<float> B, int k) {
    // Initialize bounds
    auto A_size = static_cast<int>(A.size());
    auto B_size = static_cast<int>(B.size());
    auto low    = cuda::std::max(k - B_size, 0);
    auto high   = cuda::std::min(k, A_size);
    // Binary search
    while (true) {
        auto i = cuda::std::midpoint(low, high); // (low + high) / 2;
        auto j = k - i;
        if (i > 0 && j < B_size && A[i - 1] > B[j]) {
            high = i - 1;
        }
        else if (j > 0 && i < A_size && B[j - 1] >= A[i]) {
            low = i + 1;
        }
        else {
            return i;
        }
    }
}

inline constexpr int BlockDim = 1024;

__global__
void merge_kernel(span_in<float> A, span_in<float> B, span_out<float> C) {
    int  k      = blockIdx.x * BlockDim + threadIdx.x;
    auto A_size = static_cast<int>(A.size());
    auto B_size = static_cast<int>(B.size());
    if (k < A_size + B_size) {
        auto i = co_rank(A, B, k);
        auto j = k - i;
        if (j == B_size || (i < A_size && A[i] <= B[j])) {
            C[k] = A[i];
        }
        else {
            C[k] = B[j];
        }
    }
}

//-------------------------------------------------------------------------------------------------
// Merge with coarsening

inline constexpr int CoarseFactor = 4;

__global__
void merge_coarsening_kernel(span_in<float> A, span_in<float> B, span_out<float> C) {
    int  k      = (blockIdx.x * BlockDim + threadIdx.x) * CoarseFactor;
    auto A_size = static_cast<int>(A.size());
    auto B_size = static_cast<int>(B.size());
    if (k < A_size + B_size) {
        auto i      = co_rank(A, B, k);
        auto j      = k - i;
        auto k_next = cuda::std::min(k + CoarseFactor, A_size + B_size);
        auto i_next = co_rank(A, B, k_next);
        auto j_next = k_next - i_next;
        merge_sequential(A.subspan(i, i_next - i), B.subspan(j, j_next - j), C.subspan(k));
    }
}

//-------------------------------------------------------------------------------------------------
// Merge with register tiling

template <int NumItems>
using array_t = cuda::std::array<float, NumItems>;

__global__
void merge_tiling_kernel(span_in<float> A, span_in<float> B, span_out<float> C) {
    __shared__ array_t<BlockDim> A_array_smem;
    __shared__ array_t<BlockDim> C_smem;
    __shared__ int               i_block_smem;
    __shared__ int               i_next_block_smem;
    // Find the block's segments
    int  k_block    = blockIdx.x * BlockDim;
    auto A_size     = static_cast<int>(A.size());
    auto B_size     = static_cast<int>(B.size());
    int  kNextBlock = cuda::std::min(static_cast<int>(blockIdx.x + 1) * BlockDim, A_size + B_size);
    if (threadIdx.x == 0) {
        i_block_smem      = co_rank(A, B, k_block);
        i_next_block_smem = co_rank(A, B, kNextBlock);
    }
    __syncthreads();
    auto j_block      = k_block - i_block_smem;
    auto j_next_block = kNextBlock - i_next_block_smem;
    // Load block's segments to shared memory
    auto m_block = i_next_block_smem - i_block_smem;
    auto A_smem  = cuda::std::span(A_array_smem).subspan(0, m_block); // A: [0, m_block)
    if (threadIdx.x < m_block) {
        A_smem[threadIdx.x] = A[i_block_smem + threadIdx.x];
    }
    auto n_block = j_next_block - j_block;
    auto B_smem  = cuda::std::span(A_array_smem).subspan(m_block, n_block);
    if (threadIdx.x < n_block) {
        B_smem[threadIdx.x] = B[j_block + threadIdx.x];
    }
    __syncthreads();
    // Merge in shared memory
    int k = threadIdx.x;
    if (k < m_block + n_block) {
        auto i = co_rank(A_smem, B_smem, k);
        auto j = k - i;
        if (j == n_block || (i < m_block && A_smem[i] <= B_smem[j])) {
            C_smem[k] = A_smem[i];
        }
        else {
            C_smem[k] = B_smem[j];
        }
    }
    __syncthreads();
    // Write block's segment to global memory
    if (threadIdx.x < m_block + n_block) {
        C[k_block + threadIdx.x] = C_smem[threadIdx.x];
    }
}

//-------------------------------------------------------------------------------------------------
// Merge with coarsening and register tiling

__global__
void merge_coarsening_tiling_kernel(span_in<float> A, span_in<float> B, span_out<float> C) {
    __shared__ array_t<CoarseFactor * BlockDim> C_smem;
    __shared__ array_t<CoarseFactor * BlockDim> A_array_smem;
    __shared__ int                              i_block_smem;
    __shared__ int                              i_next_block_smem;
    // Find the block's segments
    auto A_size       = static_cast<int>(A.size());
    auto B_size       = static_cast<int>(B.size());
    int  k_block      = blockIdx.x * BlockDim * CoarseFactor;
    int  k_next_block = (blockIdx.x < gridDim.x - 1) ? (k_block + BlockDim * CoarseFactor)
                                                     : (A_size + B_size);
    if (threadIdx.x == 0) {
        i_block_smem      = co_rank(A, B, k_block);
        i_next_block_smem = co_rank(A, B, k_next_block);
    }
    __syncthreads();
    auto j_block      = k_block - i_block_smem;
    auto j_next_block = k_next_block - i_next_block_smem;
    // Load block's segments to shared memory
    auto m_block = i_next_block_smem - i_block_smem;
    auto A_smem  = cuda::std::span(A_array_smem).subspan(0, m_block); // A: [0, m_block)
    for (int i = threadIdx.x; i < m_block; i += BlockDim) {
        A_smem[i] = A[i_block_smem + i];
    }
    auto n_block = j_next_block - j_block;
    // B: [m_block, m_block + n_block)
    auto B_smem = cuda::std::span(A_array_smem).subspan(m_block, n_block);
    for (int j = threadIdx.x; j < n_block; j += BlockDim) {
        B_smem[j] = B[j_block + j];
    }
    __syncthreads();
    // Merge in shared memory
    int k = threadIdx.x * CoarseFactor;
    if (k < m_block + n_block) {
        auto i      = co_rank(A_smem, B_smem, k);
        auto j      = k - i;
        auto k_next = cuda::std::min(k + CoarseFactor, m_block + n_block);
        auto i_next = co_rank(A_smem, B_smem, k_next);
        auto j_next = k_next - i_next;
        merge_sequential(A_smem.subspan(i, i_next - i), B_smem.subspan(j, j_next - j),
                         cuda::std::span(C_smem).subspan(k));
    }
    __syncthreads();
    // Write block's segment to global memory
    for (int k = threadIdx.x; k < m_block + n_block; k += BlockDim) {
        C[k_block + k] = C_smem[k];
    }
}
