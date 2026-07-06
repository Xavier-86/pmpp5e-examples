// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "kernel_utils.cuh" // lane_id
#include "span_utils.hpp"   // span_in

#include <cooperative_groups.h> // coalesced_group
#include <cuda/atomic>          // cuda::atomic_ref
#include <cuda/std/array>       // cuda::std::array
#include <cuda/std/bit>         // cuda::std::popcount
#include <cuda/std/span>        // cuda::std::span

template <typename UnaryPred>
int filter_cpu(span_in<int> input, span_out<int> output, UnaryPred pred) {
    int j = 0;
    for (auto v : input) {
        if (pred(v)) {
            output[j++] = v;
        }
    }
    return j;
}

//-------------------------------------------------------------------------------------------------
// unstable filter kernel (baseline)

template <typename UnaryPred>
__global__
void unstable_filter_kernel(span_in<int>  input,
                            span_out<int> output,
                            span_out<int> output_size,
                            UnaryPred     pred) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    int i              = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < input.size()) {
        auto val = input[i];
        if (pred(val)) {
            auto j    = atomic_ref_t{output_size[0]}.fetch_add(1, cuda::memory_order_relaxed);
            output[j] = val;
        }
    }
}

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with warp coalescing

template <typename UnaryPred>
__global__
void unstable_filter_warp_kernel(span_in<int>  input,
                                 span_out<int> output,
                                 span_out<int> output_size,
                                 UnaryPred     pred) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    int i              = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < input.size()) {
        auto val = input[i];
        if (pred(val)) {
            // Assign a leader thread
            auto active_threads = __activemask();
            auto leader         = __ffs(active_threads) - 1;
            // Find how many threads are active
            auto num_active = cuda::std::popcount(active_threads);
            // Leader allocate in output
            int j;
            if (lane_id() == leader) {
                j = atomic_ref_t{output_size[0]}.fetch_add(num_active, cuda::memory_order_relaxed);
            }
            j = __shfl_sync(active_threads, j, leader);
            // Find the position of each active thread in the output
            auto previous_threads        = (1u << lane_id()) - 1u;
            auto previous_active_threads = active_threads & previous_threads;
            auto offset                  = cuda::std::popcount(previous_active_threads);
            // Store the result
            output[j + offset] = val;
        }
    }
}

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with cooperative groups

using namespace cooperative_groups;

template <typename UnaryPred>
__global__
void unstable_filter_cooperative_groups_kernel(span_in<int>  input,
                                               span_out<int> output,
                                               span_out<int> output_size,
                                               UnaryPred     pred) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    int i              = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < input.size()) {
        auto val = input[i];
        if (pred(val)) {
            coalesced_group active_threads = coalesced_threads();
            int             j;
            if (active_threads.thread_rank() == 0) {
                j = atomic_ref_t{output_size[0]}.fetch_add(active_threads.size(),
                                                           cuda::memory_order_relaxed);
            }
            j                                        = active_threads.shfl(j, 0);
            output[j + active_threads.thread_rank()] = val;
        }
    }
}

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with privatization

inline constexpr int BlockDim = 1024;

template <typename UnaryPred>
__global__
void unstable_filter_privatization_kernel(span_in<int>  input,
                                          span_out<int> output,
                                          span_out<int> output_size,
                                          UnaryPred     pred) {
    using atomic_ref_t      = cuda::atomic_ref<int, cuda::thread_scope_device>;
    using atomic_ref_smem_t = cuda::atomic_ref<int, cuda::thread_scope_block>;
    // Declare and intialize private output list
    __shared__ cuda::std::array<int, BlockDim> output_smem;
    __shared__ int                             output_size_smem;
    if (threadIdx.x == 0) {
        output_size_smem = 0;
    }
    __syncthreads();
    // Filter in the private lists
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < input.size()) {
        auto val = input[i];
        if (pred(val)) {
            auto j = atomic_ref_smem_t{output_size_smem}.fetch_add(1, cuda::memory_order_relaxed);
            output_smem[j] = val;
        }
    }
    __syncthreads();
    // Update the public counter
    __shared__ int j;
    if (threadIdx.x == 0) {
        j = atomic_ref_t{output_size[0]}.fetch_add(output_size_smem, cuda::memory_order_relaxed);
    }
    __syncthreads();
    // Write to the public list
    if (threadIdx.x < output_size_smem) {
        output[j + threadIdx.x] = output_smem[threadIdx.x];
    }
}

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with privatization and coarsening

inline constexpr int CoarseFactor = 8;

template <typename UnaryPred>
__global__
void unstable_filter_privatization_coarsening_kernel(span_in<int>  input,
                                                     span_out<int> output,
                                                     span_out<int> output_size,
                                                     UnaryPred     pred) {
    using atomic_ref_t      = cuda::atomic_ref<int, cuda::thread_scope_device>;
    using atomic_ref_smem_t = cuda::atomic_ref<int, cuda::thread_scope_block>;
    __shared__ cuda::std::array<int, BlockDim * CoarseFactor> output_smem;
    __shared__ int                                            output_size_smem;
    if (threadIdx.x == 0) {
        output_size_smem = 0;
    }
    __syncthreads();
    for (int c = 0; c < CoarseFactor; ++c) {
        int i = blockIdx.x * BlockDim * CoarseFactor + c * BlockDim + threadIdx.x;
        if (i < input.size()) {
            auto val = input[i];
            if (pred(val)) {
                auto j         = atomic_ref_smem_t{output_size_smem}.fetch_add(1,
                                                                               cuda::memory_order_relaxed);
                output_smem[j] = val;
            }
        }
    }
    __syncthreads();
    __shared__ int j;
    if (threadIdx.x == 0) {
        j = atomic_ref_t{output_size[0]}.fetch_add(output_size_smem, cuda::memory_order_relaxed);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < output_size_smem; i += BlockDim) {
        output[j + i] = output_smem[i];
    }
}

//-------------------------------------------------------------------------------------------------
//  stable filter kernel

__device__ __forceinline__
int grid_exclusive_scan(int value, span_out<int> partial_sums, span_out<int> flags) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    __shared__ cuda::std::array<int, BlockDim> buffer1_array_smem;
    __shared__ cuda::std::array<int, BlockDim> buffer2_array_smem;
    span_out<int>                              input_smem{buffer1_array_smem};
    span_out<int>                              output_smem{buffer2_array_smem};
    input_smem[threadIdx.x] = value;
    __syncthreads();
    // Local scan
    for (int stride = 1; stride <= BlockDim / 2; stride *= 2) {
        auto partial             = (threadIdx.x >= stride) ? input_smem[threadIdx.x - stride] : 0;
        output_smem[threadIdx.x] = input_smem[threadIdx.x] + partial;
        __syncthreads();
        cuda::std::swap(input_smem, output_smem);
    }
    // Scan partial sums
    __shared__ int prev_partial_sum_smem;
    if (threadIdx.x == 0) {
        if (blockIdx.x > 0) {
            atomic_ref_t prev_flag_atomic_ref{flags[blockIdx.x - 1]};
            // Wait for previous block to pass partial sum
            while (prev_flag_atomic_ref.load(cuda::memory_order_acquire) == 0) {
                ;
            }
            // Read the previous block's partial sum
            prev_partial_sum_smem = partial_sums[blockIdx.x - 1];
        }
        else {
            prev_partial_sum_smem = 0;
        }
        // Write this block's partial sum
        partial_sums[blockIdx.x] = prev_partial_sum_smem + input_smem[BlockDim - 1];
        // Set this block's flag
        atomic_ref_t{flags[blockIdx.x]}.fetch_add(1, cuda::memory_order_release);
    }
    __syncthreads();
    // Add
    return prev_partial_sum_smem + (threadIdx.x == 0 ? 0 : input_smem[threadIdx.x - 1]);
}

template <typename UnaryPred>
__global__
void stable_filter_kernel(span_in<int>  input,
                          span_out<int> output,
                          span_out<int> output_size,
                          span_out<int> partial_sums,
                          span_out<int> flags,
                          UnaryPred     pred) {
    int  i      = blockIdx.x * blockDim.x + threadIdx.x;
    auto val    = i < input.size() ? input[i] : 0;
    auto keep   = i < input.size() && pred(val);
    auto offset = grid_exclusive_scan(keep, partial_sums, flags);
    if (keep) {
        output[offset] = val;
    }
    if (i == input.size() - 1) {
        output_size[0] = offset + keep;
    }
}
