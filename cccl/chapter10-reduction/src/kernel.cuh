// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "kernel_utils.cuh" // WarpSize
#include "span_utils.hpp"   // to_span

#include <cuda/atomic> // cuda::atomic_ref
#include <cuda/warp>   // cuda::device::warp_shuffle_down

float reduce_cpu(span_in<float> h_input) {
    float sum = 0.0f;
    for (auto x : h_input) {
        sum += x;
    }
    return sum;
}

//-------------------------------------------------------------------------------------------------
// GPU Reduction with atomic operations

inline constexpr int BlockDim = 1024;

__global__
void reduce_atomic_kernel(span_in<float> d_input, span_out<float> d_sum_output) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    int i              = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < d_input.size()) {
        atomic_ref_t{d_sum_output[0]}.fetch_add(d_input[i], cuda::memory_order_relaxed);
    }
}

//-------------------------------------------------------------------------------------------------
// Reduction with tree computation

__global__
void reduce_tree_kernel(span_out<float> d_input, span_out<float> d_sum_output) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    int segment_start  = 2 * blockDim.x * blockIdx.x;
    int i              = segment_start + 2 * threadIdx.x;
    for (int stride = 1; stride <= blockDim.x; stride *= 2) {
        if (threadIdx.x % stride == 0 && i + stride < d_input.size()) {
            d_input[i] += d_input[i + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomic_ref_t{d_sum_output[0]}.fetch_add(d_input[i], cuda::memory_order_relaxed);
    }
}

//-------------------------------------------------------------------------------------------------
// Reduction with thread divergence

__global__
void reduce_divergence_kernel(span_out<float> d_input, span_out<float> d_sum_output) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    int segment_start  = 2 * BlockDim * blockIdx.x;
    int i              = segment_start + threadIdx.x;
    for (int stride = BlockDim; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            d_input[i] += d_input[i + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomic_ref_t{d_sum_output[0]}.fetch_add(d_input[i], cuda::memory_order_relaxed);
    }
}

//-------------------------------------------------------------------------------------------------
// Reduction with shared memory

__global__
void reduce_smem_kernel(span_in<float> d_input, span_out<float> d_sum_output) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    __shared__ float input_smem[BlockDim];
    int              segment_start = 2 * blockDim.x * blockIdx.x;
    int              i             = segment_start + threadIdx.x;
    // Load data to shared memory
    input_smem[threadIdx.x] = d_input[i] + d_input[i + BlockDim];
    __syncthreads();
    // Reduction tree in shared memory
    for (int stride = BlockDim / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            input_smem[threadIdx.x] += input_smem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    // Accumulate partial sum
    if (threadIdx.x == 0) {
        atomic_ref_t{d_sum_output[0]}.fetch_add(input_smem[0], cuda::memory_order_relaxed);
    }
}

//-------------------------------------------------------------------------------------------------
// Reduction with warp shuffle

// The most efficient way to perform a warp reduction can be achieved using cub::WarpReduce:
//   using WarpReduce = cub::WarpReduce<float>;
//   __shared__ typename WarpReduce::TempStorage temp_storage;
//   partial_sum = WarpReduce{temp_storage}.Sum(partial_sum);

// NOTE: only the first lane in a warp holds the final result
__device__ __forceinline__
float warp_reduce(float value) {
    float partial_sum = value;
    for (int stride = WarpSize / 2; stride > 0; stride /= 2) {
        partial_sum += cuda::device::warp_shuffle_down(partial_sum, stride);
    }
    return partial_sum;
}

__global__
void reduce_warp_shuffle_kernel(span_in<float> d_input, span_out<float> d_sum_output) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    __shared__ float input_smem[BlockDim];
    int              segment_start = 2 * blockDim.x * blockIdx.x;
    int              i             = segment_start + threadIdx.x;
    // Load data to shared memory
    input_smem[threadIdx.x] = d_input[i] + d_input[i + BlockDim];
    __syncthreads();
    // Reduction tree in shared memory
    for (int stride = BlockDim / 2; stride > WarpSize; stride /= 2) {
        if (threadIdx.x < stride) {
            input_smem[threadIdx.x] += input_smem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x < WarpSize) {
        // Reduction tree with shuffle instructions
        auto partial_sum = input_smem[threadIdx.x] + input_smem[threadIdx.x + WarpSize];
        partial_sum      = warp_reduce(partial_sum);
        // Accumulate partial sum
        if (threadIdx.x == 0) {
            atomic_ref_t{d_sum_output[0]}.fetch_add(partial_sum, cuda::memory_order_relaxed);
        }
    }
}

//-------------------------------------------------------------------------------------------------
// Reduction two-stage with warp shuffle

__global__
void reduce_two_stage_kernel(span_in<float> d_input, span_out<float> d_sum_output) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    __shared__ float partial_sum_smem[BlockDim / WarpSize];
    int              segment_start = 2 * blockDim.x * blockIdx.x;
    int              i             = segment_start + threadIdx.x;
    // Load data to registers
    auto partial_sum = d_input[i] + d_input[i + BlockDim];
    // Reduction tree with shuffle instructions
    partial_sum = warp_reduce(partial_sum);
    // Combine partial sums in shared memory
    if (lane_id() == 0) {
        partial_sum_smem[threadIdx.x / WarpSize] = partial_sum;
    }
    __syncthreads();
    if (threadIdx.x < WarpSize) {
        // Reduction tree with shuffle instructions
        auto partial_sum = partial_sum_smem[threadIdx.x];
        partial_sum      = warp_reduce(partial_sum);
        // Accumulate partial sum
        if (threadIdx.x == 0) {
            atomic_ref_t{d_sum_output[0]}.fetch_add(partial_sum, cuda::memory_order_relaxed);
        }
    }
}

//-------------------------------------------------------------------------------------------------
// Reduction two-stage with coarsening

inline constexpr int CoarseFactor = 16;

__global__
void reduce_coarse_kernel(span_in<float> d_input, span_out<float> d_sum_output) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    __shared__ float partial_sum_smem[BlockDim / WarpSize];
    int              segment_start = CoarseFactor * 2 * blockDim.x * blockIdx.x;
    int              i             = segment_start + threadIdx.x;
    // Load data to registers
    float partial_sum = 0.0f;
    for (int tile = 0; tile < CoarseFactor * 2; ++tile) {
        partial_sum += d_input[i + tile * BlockDim];
    }
    // Reduction tree with shuffle instructions
    partial_sum = warp_reduce(partial_sum);
    // Combine partial sums in shared memory
    if (lane_id() == 0) {
        partial_sum_smem[threadIdx.x / WarpSize] = partial_sum;
    }
    __syncthreads();
    if (threadIdx.x < WarpSize) {
        // Reduction tree with shuffle instructions
        auto partial_sum = partial_sum_smem[threadIdx.x];
        partial_sum      = warp_reduce(partial_sum);
        // Accumulate partial sum
        if (threadIdx.x == 0) {
            atomic_ref_t{d_sum_output[0]}.fetch_add(partial_sum, cuda::memory_order_relaxed);
        }
    }
}

//-------------------------------------------------------------------------------------------------
// Reduction one-stage with coarsening and warp shuffle

__global__
void reduce_one_stage_smem_kernel(span_in<float> d_input, span_out<float> d_sum_output) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    __shared__ float input_smem[BlockDim];
    int              segment_start = CoarseFactor * 2 * blockDim.x * blockIdx.x;
    int              i             = segment_start + threadIdx.x;
    // Load data to shared memory
    float thread_sum = 0.0f;
    for (int tile = 0; tile < CoarseFactor * 2; ++tile) {
        thread_sum += d_input[i + tile * BlockDim];
    }
    input_smem[threadIdx.x] = thread_sum;
    __syncthreads();
    // Reduction tree in shared memory
    for (int stride = BlockDim / 2; stride > WarpSize; stride /= 2) {
        if (threadIdx.x < stride) {
            input_smem[threadIdx.x] += input_smem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x < WarpSize) {
        // Reduction tree with shuffle instructions
        auto partial_sum = input_smem[threadIdx.x] + input_smem[threadIdx.x + WarpSize];
        for (int stride = WarpSize / 2; stride > 0; stride /= 2) {
            partial_sum += cuda::device::warp_shuffle_down(partial_sum, stride);
        }
        // Accumulate partial sum
        if (threadIdx.x == 0) {
            atomic_ref_t{d_sum_output[0]}.fetch_add(partial_sum, cuda::memory_order_relaxed);
        }
    }
}
