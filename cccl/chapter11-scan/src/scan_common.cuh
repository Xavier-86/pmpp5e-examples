// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "kernel_utils.cuh" // WarpSize
#include "span_utils.hpp"   // span_in

#include <cuda/atomic>    // cuda::atomic_ref
#include <cuda/std/array> // cuda::std::array
#include <cuda/warp>      // cuda::device::warp_shuffle_up

template <int NumItems>
using array_t                 = cuda::std::array<float, NumItems>;

inline constexpr int BlockDim = 1024;
inline constexpr int NumWarps = BlockDim / WarpSize;

__device__ __forceinline__
float warp_scan(float value) {
    #pragma unroll
    for (int stride = 1; stride < WarpSize; stride *= 2) {
        float leftVal = cuda::device::warp_shuffle_up(value, stride);
        if (lane_id() >= stride) {
            value += leftVal;
        }
    }
    return value;
}

__device__ __forceinline__
float block_scan(float value) {
    __shared__ array_t<NumWarps> warp_sums_smem;
    auto                         thread_partial_sum = warp_scan(value); // Warp-level scan
    // Collect warp partial sums
    if (lane_id() == WarpSize - 1) {
        warp_sums_smem[warp_id()] = thread_partial_sum;
    }
    __syncthreads();
    // Scan warp partial sums
    if (warp_id() == 0) {
        auto partial_sum = (threadIdx.x < NumWarps) ? warp_sums_smem[threadIdx.x] : 0;
        partial_sum      = warp_scan(partial_sum);
        if (threadIdx.x < NumWarps) {
            warp_sums_smem[threadIdx.x] = partial_sum;
        }
    }
    __syncthreads();
    if (warp_id() > 0) {
        thread_partial_sum += warp_sums_smem[warp_id() - 1];
    }
    return thread_partial_sum;
}

template <size_t N>
__device__ __forceinline__
void block_scan_multi_values(cuda::std::span<float, N> thread_data_smem) {
    __shared__ array_t<BlockDim> thread_sums_smem;
    #pragma unroll
    for (int c = 1; c < N; ++c) {
        thread_data_smem[c] += thread_data_smem[c - 1];
    }
    // Block-wide scan of thread sums
    auto thread_sum = thread_data_smem.back(); // last element
    thread_sum      = block_scan(thread_sum);
    // Collect thread partial sums
    thread_sums_smem[threadIdx.x] = thread_sum;
    __syncthreads();
    // Add previous thread's partial sums
    if (threadIdx.x > 0) {
        auto prev_partial_sum = thread_sums_smem[threadIdx.x - 1];
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            thread_data_smem[c] += prev_partial_sum;
        }
    }
}

// clang-format off
template <size_t Size>
__device__ __forceinline__
array_t<Size> inclusive_scan_thread(cuda::std::span<float, Size> input) {
    // clang-format on
    array_t<Size> buffer_reg;
    buffer_reg[0] = input[0];
    #pragma unroll
    for (int c = 1; c < Size; ++c) {
        buffer_reg[c] = input[c] + buffer_reg[c - 1];
    }
    return buffer_reg;
}

template <size_t Size>
__device__ __forceinline__
auto block_scan_multi_values_on_registers(cuda::std::span<float, Size> thread_segment_smem) {
    __shared__ array_t<BlockDim> thread_sums_smem;
    auto                         buffer_reg = inclusive_scan_thread(thread_segment_smem);
    // Block-wide scan of thread sums
    auto thread_sum = buffer_reg.back(); // last element
    thread_sum      = block_scan(thread_sum);
    // Collect thread partial sums
    thread_sums_smem[threadIdx.x] = thread_sum;
    __syncthreads();
    // Add previous thread's partial sums
    auto prev_partial_sum = (threadIdx.x > 0) ? thread_sums_smem[threadIdx.x - 1] : 0;
    #pragma unroll
    for (int c = 0; c < Size; ++c) {
        buffer_reg[c] += prev_partial_sum;
    }
    return buffer_reg;
}

template <int CoarseFactorParam>
__device__ __forceinline__
void load_data_to_smem(int block_id, span_in<float> input, span_out<float> buffer_smem) {
    int block_segment = CoarseFactorParam * block_id * blockDim.x;
    #pragma unroll
    for (int c = 0; c < CoarseFactorParam; ++c) {
        auto offset         = c * BlockDim + threadIdx.x;
        buffer_smem[offset] = input[block_segment + offset];
    }
}

template <int CoarseFactorParam>
__device__ __forceinline__
void store_data_to_gmem(int block_id, span_in<float> buffer_smem, span_out<float> output) {
    int block_segment = CoarseFactorParam * block_id * blockDim.x;
    #pragma unroll
    for (int c = 0; c < CoarseFactorParam; ++c) {
        auto offset                    = c * BlockDim + threadIdx.x;
        output[block_segment + offset] = buffer_smem[offset];
    }
}

__device__ __forceinline__
float inter_block_scan(float           value,
                       int             active_thread,
                       int             block_id,
                       span_out<float> partial_sums,
                       span_out<int>   flags) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    __shared__ float prev_block_partial_sum_smem;
    if (threadIdx.x == active_thread) {
        if (block_id > 0) {
            atomic_ref_t prev_flag_atomic_ref{flags[block_id - 1]};
            // Wait for previous block to pass partial sum
            while (prev_flag_atomic_ref.load(cuda::memory_order_acquire) == 0) {
                ;
            }
            // Read the previous block's partial sum
            prev_block_partial_sum_smem = partial_sums[block_id - 1];
        }
        else {
            prev_block_partial_sum_smem = 0.0f;
        }
        // Write this block's partial sum
        partial_sums[block_id] = prev_block_partial_sum_smem + value;
        // Set this block's flag
        atomic_ref_t{flags[block_id]}.fetch_add(1, cuda::memory_order_release);
    }
    __syncthreads();
    return prev_block_partial_sum_smem;
}
