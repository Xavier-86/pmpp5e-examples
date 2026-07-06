// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "cuda/std/__atomic/order.h"
#include "kernel_utils.cuh" // WarpSize
#include "scan_common.cuh"  // float
#include "span_utils.hpp"   // span_in

#include <cuda/atomic>      // cuda::atomic_ref
#include <cuda/std/bit>     // cuda::std::bit_cast
#include <cuda/std/cstdint> // uint64_t
#include <cuda/std/span>    // cuda::std::span
#include <cuda/warp>        // cuda::device::warp_shuffle_down

/**************************************************************************************************
 * Strategy: Reduce-Scan-Scan
 *************************************************************************************************/

namespace inclusive_scan::kogge_stone::reduce_scan_scan {

inline constexpr int BlockDimReduce = BlockDim / 2;
inline constexpr int NumWarpsReduce = BlockDimReduce / WarpSize;

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with shared memory - Strategy: Reduce-Scan-Scan

__global__
void reduce_kernel(span_in<float> input, span_out<float> partial_sums) {
    __shared__ array_t<BlockDimReduce> input_smem;
    int                                segment = 2 * BlockDimReduce * blockIdx.x;
    int                                i       = segment + threadIdx.x;
    // Load data to shared memory
    input_smem[threadIdx.x] = input[i] + input[i + BlockDimReduce];
    __syncthreads();
// Reduction tree in shared memory
#pragma unroll
    for (int stride = BlockDimReduce / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            input_smem[threadIdx.x] += input_smem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    // Accumulate partial sum
    if (threadIdx.x == 0) {
        partial_sums[blockIdx.x] = input_smem[0];
    }
}

__global__
void scan_smem_kernel(span_in<float> input, span_in<float> partial_sums, span_out<float> output) {
    __shared__ array_t<BlockDim> buffer_smem;
    int                          i = blockIdx.x * blockDim.x + threadIdx.x;
    buffer_smem[threadIdx.x]       = input[i];
    __syncthreads();
#pragma unroll
    for (int stride = 1; stride <= BlockDim / 2; stride *= 2) {
        float v;
        if (threadIdx.x >= stride) {
            v = buffer_smem[threadIdx.x - stride];
        }
        __syncthreads();
        if (threadIdx.x >= stride) {
            buffer_smem[threadIdx.x] += v;
        }
        __syncthreads();
    }
    if (blockIdx.x > 0) {
        buffer_smem[threadIdx.x] += partial_sums[blockIdx.x - 1];
    }
    output[i] = buffer_smem[threadIdx.x];
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with double-buffering - Strategy: Reduce-Scan-Scan

__global__
void scan_double_buffering_kernel(span_in<float>  input,
                                  span_in<float>  partial_sums,
                                  span_out<float> output) {
    __shared__ array_t<BlockDim> buffer1_smem;
    __shared__ array_t<BlockDim> buffer2_smem;
    cuda::std::span              input_smem(buffer1_smem);
    cuda::std::span              output_smem(buffer2_smem);
    int                          i = blockIdx.x * blockDim.x + threadIdx.x;
    input_smem[threadIdx.x]        = input[i];
    __syncthreads();
#pragma unroll
    for (int stride = 1; stride <= BlockDim / 2; stride *= 2) {
        if (threadIdx.x >= stride) {
            output_smem[threadIdx.x] = input_smem[threadIdx.x] + input_smem[threadIdx.x - stride];
        }
        else {
            output_smem[threadIdx.x] = input_smem[threadIdx.x];
        }
        __syncthreads();
        cuda::std::swap(input_smem, output_smem);
    }
    if (blockIdx.x > 0) {
        input_smem[threadIdx.x] += partial_sums[blockIdx.x - 1];
    }
    output[i] = input_smem[threadIdx.x];
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle - Strategy: Reduce-Scan-Scan

__device__ __forceinline__
float warp_reduce(float value) {
    for (int stride = WarpSize / 2; stride > 0; stride /= 2) {
        value += cuda::device::warp_shuffle_down(value, stride);
    }
    return value;
}

__global__
void reduce_warp_shuffle_kernel(span_in<float> input, span_out<float> partial_sums) {
    __shared__ array_t<NumWarpsReduce> partial_sums_smem;
    int                                segment = 2 * blockDim.x * blockIdx.x;
    int                                i       = segment + threadIdx.x;
    // Load data to registers
    auto partial_sum = input[i] + input[i + BlockDimReduce];
    // Reduction tree with shuffle instructions
    partial_sum = warp_reduce(partial_sum);
    // Combine partial sums in shared memory
    if (lane_id() == 0) {
        partial_sums_smem[warp_id()] = partial_sum;
    }
    __syncthreads();
    if (threadIdx.x < WarpSize) {
        // Reduction tree with shuffle instructions
        auto partial_sum = (threadIdx.x < NumWarpsReduce) ? partial_sums_smem[threadIdx.x] : 0;
        partial_sum      = warp_reduce(partial_sum);
        // Accumulate partial sum
        if (threadIdx.x == 0) {
            partial_sums[blockIdx.x] = partial_sum;
        }
    }
}

__global__
void scan_with_warp_shuffle_kernel(span_in<float>  input,
                                   span_in<float>  partial_sums,
                                   span_out<float> output) {
    __shared__ array_t<NumWarps> warp_sums_smem;
    int                          segment = blockIdx.x * blockDim.x;
    auto                         value   = input[segment + threadIdx.x];
    // Warp-level scan
    value = warp_scan(value);
    // Collect warp partial sums
    if (lane_id() == WarpSize - 1) {
        warp_sums_smem[warp_id()] = value;
    }
    __syncthreads();

    // Scan partial sums
    if (warp_id() == 0) {
        auto partial_sum = (threadIdx.x < NumWarps) ? warp_sums_smem[threadIdx.x] : 0.0f;
        partial_sum      = warp_scan(partial_sum);
        if (threadIdx.x < NumWarps) {
            warp_sums_smem[threadIdx.x] = partial_sum;
        }
    }
    __syncthreads();
    // Add warp-level partial sums
    if (warp_id() > 0) {
        value += warp_sums_smem[warp_id() - 1];
    }
    if (blockIdx.x > 0) {
        value += partial_sums[blockIdx.x - 1];
    }
    output[segment + threadIdx.x] = value;
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and coarsening - Strategy: Reduce-Scan-Scan

inline constexpr int CoarseFactor = 4;

__global__
void reduce_with_coarsening_kernel(span_in<float> input, span_out<float> partial_sums) {
    __shared__ array_t<NumWarpsReduce> partial_sums_smem;
    int                                segment = CoarseFactor * 2 * BlockDimReduce * blockIdx.x;
    int                                i       = segment + threadIdx.x;
    // Load data to registers
    float partial_sum = 0.0f;
    for (int tile = 0; tile < CoarseFactor * 2; ++tile) {
        partial_sum += input[i + tile * BlockDimReduce];
    }
    // Reduction tree with shuffle instructions
    partial_sum = warp_reduce(partial_sum);
    // Combine partial sums in shared memory
    if (lane_id() == 0) {
        partial_sums_smem[warp_id()] = partial_sum;
    }
    __syncthreads();
    if (threadIdx.x < WarpSize) {
        // Reduction tree with shuffle instructions
        auto partial_sum = (threadIdx.x < NumWarpsReduce) ? partial_sums_smem[threadIdx.x] : 0.0f;
        partial_sum      = warp_reduce(partial_sum);
        // Accumulate partial sum
        if (threadIdx.x == 0) {
            partial_sums[blockIdx.x] = partial_sum;
        }
    }
}

__global__
void scan_with_coarsening_kernel(span_in<float>  input,
                                 span_in<float>  partial_sums,
                                 span_out<float> output) {
    __shared__ array_t<CoarseFactor * BlockDim> buffer_smem;
    // Load data to shared memory
    load_data_to_smem<CoarseFactor>(blockIdx.x, input, buffer_smem);
    __syncthreads();
    auto thread_segment_ptr  = buffer_smem.data() + threadIdx.x * CoarseFactor;
    auto thread_segment_smem = make_span<CoarseFactor>(thread_segment_ptr);
    block_scan_multi_values(thread_segment_smem);
    // Add previous block's partial sums
    if (blockIdx.x > 0) {
        auto prev_block_partial_sum = partial_sums[blockIdx.x - 1];
#pragma unroll
        for (int c = 0; c < CoarseFactor; ++c) {
            thread_segment_smem[c] += prev_block_partial_sum;
        }
    }
    __syncthreads();
    // Write output
    store_data_to_gmem<CoarseFactor>(blockIdx.x, buffer_smem, output);
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and register tiling - Strategy: Reduce-Scan-Scan

__global__
void scan_with_register_tiling_kernel(span_in<float>  input,
                                      span_in<float>  partial_sums,
                                      span_out<float> output) {
    __shared__ array_t<CoarseFactor * BlockDim> buffer_smem;
    // Load data to shared memory
    load_data_to_smem<CoarseFactor>(blockIdx.x, input, buffer_smem);
    __syncthreads();
    // Scan thread subsegment
    auto thread_segment_ptr  = buffer_smem.data() + threadIdx.x * CoarseFactor;
    auto thread_segment_smem = make_span<CoarseFactor>(thread_segment_ptr);
    auto buffer_reg          = block_scan_multi_values_on_registers(thread_segment_smem);
    // Add previous block's partial sums
    auto prev_block_partial_sum = (blockIdx.x > 0) ? partial_sums[blockIdx.x - 1] : 0.0f;
#pragma unroll
    for (int c = 0; c < CoarseFactor; ++c) {
        thread_segment_smem[c] = buffer_reg[c] + prev_block_partial_sum;
    }
    __syncthreads();
    // Write output
    store_data_to_gmem<CoarseFactor>(blockIdx.x, buffer_smem, output);
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel single pass - Strategy: Reduce-Scan-Scan

inline constexpr int CoarseFactorTiling = 8;

__device__ float block_reduce(float value) {
    __shared__ array_t<NumWarps> partial_sums_smem;
    // Reduction tree with shuffle instructions
    auto partial_sum = warp_reduce(value);
    // Combine partial sums in shared memory
    if (lane_id() == 0) {
        partial_sums_smem[warp_id()] = partial_sum;
    }
    __syncthreads();
    if (warp_id() == 0) {
        // Reduction tree with shuffle instructions
        partial_sum = partial_sums_smem[lane_id()];
        partial_sum = warp_reduce(partial_sum);
    }
    return partial_sum;
}

__global__
void scan_single_pass_kernel(span_in<float>  input,
                             span_out<float> output,
                             span_out<float> partial_sums,
                             span_out<int>   block_counter,
                             span_out<int>   flags) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    __shared__ array_t<CoarseFactorTiling * BlockDim> buffer_smem;
    __shared__ array_t<BlockDim> thread_sums;
    __shared__ int               block_id_smem;
    if (threadIdx.x == 0) {
        block_id_smem = atomic_ref_t{block_counter[0]}.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();
    auto block_id = block_id_smem;
    // Load data to shared memory
    load_data_to_smem<CoarseFactorTiling>(block_id, input, buffer_smem);
    __syncthreads();

    // Scan thread subsegment
    auto thread_segment_ptr  = buffer_smem.data() + threadIdx.x * CoarseFactorTiling;
    auto thread_segment_smem = make_span<CoarseFactorTiling>(thread_segment_ptr);
    auto buffer_reg          = inclusive_scan_thread(thread_segment_smem);
    // Block-wide reduce of thread sums
    auto thread_sum = buffer_reg.back(); // last element
    auto block_sum  = block_reduce(thread_sum);
    // Scan block partial sums
    auto prev_block_partial_sum = inter_block_scan(block_sum, /*active_thread=*/0, block_id,
                                                   partial_sums, flags);
    // Block-wide scan of thread sums
    thread_sums[threadIdx.x] = block_scan(thread_sum);
    __syncthreads();

    // Add previous thread's partial sums and previous block's partial sum
    auto prev_thread_partial_sum = (threadIdx.x > 0) ? thread_sums[threadIdx.x - 1] : 0.0f;
#pragma unroll
    for (int c = 0; c < CoarseFactorTiling; ++c) {
        thread_segment_smem[c] = buffer_reg[c] + prev_thread_partial_sum + prev_block_partial_sum;
    }
    __syncthreads();
    // Write output
    store_data_to_gmem<CoarseFactorTiling>(block_id, buffer_smem, output);
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel single pass with decoupled look-back - Strategy: Reduce-Scan-Scan

enum class Flag { SumUnavailable = 0, SumAvailable = 1, ScannedSumAvailable = 2 };

struct FlaggedSum {
    Flag  flag;
    float sum;
};

__device__ __forceinline__
float inter_block_scan_decoupled(float block_sum, int block_id, span_out<uint64_t> flagged_sums) {
    using atomic_ref_t           = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
    using atomic_ref_smem_t      = cuda::atomic_ref<int, cuda::thread_scope_block>;
    using atomic_ref_data_smem_t = cuda::atomic_ref<float, cuda::thread_scope_block>;
    __shared__ int   latest_scanned_id_smem;
    __shared__ float prev_block_partial_sum_smem;
    // Read previous blocks' sums
    FlaggedSum flagged_sum;
    bool       some_sums_unavailable;
    bool       some_scanned_sums_available;
    do {
        if (block_id + threadIdx.x >= BlockDim) {
            auto& flagged_sum_ref = flagged_sums[block_id + threadIdx.x - BlockDim];
            auto  combined        = atomic_ref_t{flagged_sum_ref}.load(cuda::memory_order_acquire);
            flagged_sum           = cuda::std::bit_cast<FlaggedSum>(combined);
        }
        else {
            flagged_sum.flag = Flag::ScannedSumAvailable;
            flagged_sum.sum  = 0.0f;
        }
        some_sums_unavailable       = __syncthreads_or(flagged_sum.flag == Flag::SumUnavailable);
        some_scanned_sums_available = __syncthreads_or(flagged_sum.flag ==
                                                       Flag::ScannedSumAvailable);
    } while (some_sums_unavailable || !some_scanned_sums_available);

    // Add sums starting with the latest block with a scanned sum
    if (threadIdx.x == 0) {
        latest_scanned_id_smem      = 0;
        prev_block_partial_sum_smem = 0.0f;
    }
    __syncthreads();
    if (flagged_sum.flag == Flag::ScannedSumAvailable) {
        atomic_ref_smem_t{latest_scanned_id_smem}.fetch_max(threadIdx.x,
                                                            cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (threadIdx.x >= latest_scanned_id_smem) {
        atomic_ref_data_smem_t{prev_block_partial_sum_smem}.fetch_add(flagged_sum.sum,
                                                                      cuda::memory_order_relaxed);
    }
    __syncthreads();
    // Broadcast the block's scanned sum
    if (threadIdx.x == 0) {
        FlaggedSum flagged_sum{Flag::ScannedSumAvailable, prev_block_partial_sum_smem + block_sum};
        auto       combined = cuda::std::bit_cast<uint64_t>(flagged_sum);
        atomic_ref_t{flagged_sums[block_id]}.exchange(combined, cuda::memory_order_release);
    }
    return prev_block_partial_sum_smem;
}

__global__
void scan_single_pass_decoupled_kernel(span_in<float>     input,
                                       span_out<float>    output,
                                       span_out<int>      block_counter,
                                       span_out<uint64_t> flagged_sums) {
    using atomic_ref_t = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
    __shared__ array_t<CoarseFactorTiling * BlockDim> buffer_smem;
    __shared__ array_t<BlockDim> thread_sums;
    __shared__ int               block_id_smem;
    if (threadIdx.x == 0) {
        using counter_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
        block_id_smem = counter_ref_t{block_counter[0]}.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();
    auto block_id = block_id_smem;
    // Load data to shared memory
    load_data_to_smem<CoarseFactorTiling>(block_id, input, buffer_smem);
    __syncthreads();
    // Scan thread subsegment
    auto thread_segment_ptr  = buffer_smem.data() + threadIdx.x * CoarseFactorTiling;
    auto thread_segment_smem = make_span<CoarseFactorTiling>(thread_segment_ptr);
    auto buffer_reg          = inclusive_scan_thread(thread_segment_smem);
    // Block-wide reduce of thread sums
    auto thread_sum = buffer_reg.back(); // last element
    auto block_sum  = block_reduce(thread_sum);

    // Broadcast the block's sum
    if (threadIdx.x == 0) {
        FlaggedSum flagged_sum{Flag::SumAvailable, block_sum};
        auto       combined = cuda::std::bit_cast<uint64_t>(flagged_sum);
        atomic_ref_t{flagged_sums[block_id]}.exchange(combined);
    }
    __syncthreads();
    auto prev_block_partial_sum = inter_block_scan_decoupled(block_sum, block_id, flagged_sums);
    // Block-wide scan of thread sums and collect thread partial sums
    thread_sums[threadIdx.x] = block_scan(thread_sum);
    __syncthreads();
    // Add previous previous thread's partial sums and previous block's partial sum
    auto prev_thread_partial_sum = (threadIdx.x > 0) ? thread_sums[threadIdx.x - 1] : 0.0f;
#pragma unroll
    for (int c = 0; c < CoarseFactorTiling; ++c) {
        thread_segment_smem[c] = buffer_reg[c] + prev_thread_partial_sum + prev_block_partial_sum;
    }
    __syncthreads();
    // Write output
    store_data_to_gmem<CoarseFactorTiling>(block_id, buffer_smem, output);
}

} // namespace inclusive_scan::kogge_stone::reduce_scan_scan
