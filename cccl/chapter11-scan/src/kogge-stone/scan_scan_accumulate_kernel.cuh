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

inline void inclusive_scan_cpu(span_in<float> input, span_out<float> output) {
    output[0] = input[0];
    for (size_t i = 1; i < input.size(); ++i) {
        output[i] = output[i - 1] + input[i];
    }
}

/**************************************************************************************************
 * Strategy: Scan-Scan-Accumulate
 *************************************************************************************************/

namespace inclusive_scan::kogge_stone::scan_scan_accumulate {

__global__
void propagate_add_kernel(span_in<float> partial_sums, span_out<float> output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0) {
        output[i] += partial_sums[blockIdx.x - 1];
    }
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel (baseline) - Strategy: Scan-Scan-Accumulate

__global__
void scan_baseline_kernel(span_in<float>  input,
                          span_out<float> output,
                          span_out<float> partial_sums) {
    int i     = blockIdx.x * BlockDim + threadIdx.x;
    output[i] = input[i];
    __syncthreads();
    #pragma unroll
    for (int stride = 1; stride <= BlockDim / 2; stride *= 2) {
        auto value = (threadIdx.x >= stride) ? output[i - stride] : 0.0f;
        __syncthreads();
        if (threadIdx.x >= stride) {
            output[i] += value;
        }
        __syncthreads();
    }
    if (threadIdx.x == BlockDim - 1) {
        partial_sums[blockIdx.x] = output[i];
    }
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with shared memory - Strategy: Scan-Scan-Accumulate

__global__
void scan_smem_kernel(span_in<float> input, span_out<float> output, span_out<float> partial_sums) {
    __shared__ array_t<BlockDim> buffer_smem;
    int                          i = blockIdx.x * BlockDim + threadIdx.x;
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
    if (threadIdx.x == BlockDim - 1) {
        partial_sums[blockIdx.x] = buffer_smem[threadIdx.x];
    }
    output[i] = buffer_smem[threadIdx.x];
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with double-buffering - Strategy: Scan-Scan-Accumulate

__global__
void scan_double_buffering_kernel(span_in<float>  input,
                                  span_out<float> output,
                                  span_out<float> partial_sums) {
    __shared__ array_t<BlockDim> buffer1_smem;
    __shared__ array_t<BlockDim> buffer2_smem;
    cuda::std::span              input_smem(buffer1_smem);
    cuda::std::span              output_smem(buffer2_smem);
    int                          i = blockIdx.x * BlockDim + threadIdx.x;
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
    if (threadIdx.x == BlockDim - 1) {
        partial_sums[blockIdx.x] = input_smem[threadIdx.x];
    }
    output[i] = input_smem[threadIdx.x];
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle - Strategy: Scan-Scan-Accumulate

__global__
void scan_with_warp_shuffle_kernel(span_in<float>  input,
                                   span_out<float> output,
                                   span_out<float> partial_sums) {
    int  i     = blockIdx.x * blockDim.x + threadIdx.x;
    auto value = input[i];
    value      = block_scan(value);
    if (threadIdx.x == blockDim.x - 1) {
        partial_sums[blockIdx.x] = value;
    }
    output[i] = value;
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and coarsening - Strategy: Scan-Scan-Accumulate

inline constexpr int CoarseFactor = 4;

template <int CoarseFactorParam>
__global__
void propagate_add_coarsening_kernel(span_in<float> partial_sums, span_out<float> output) {
    int block_segment = CoarseFactorParam * blockIdx.x * BlockDim;
    if (blockIdx.x > 0) {
        #pragma unroll
        for (int c = 0; c < CoarseFactorParam; ++c) {
            output[block_segment + c * BlockDim + threadIdx.x] += partial_sums[blockIdx.x - 1];
        }
    }
}

__global__
void scan_with_coarsening_kernel(span_in<float>  input,
                                 span_out<float> output,
                                 span_out<float> partial_sums) {
    __shared__ array_t<CoarseFactor * BlockDim> buffer_smem;
    // Load data to shared memory
    load_data_to_smem<CoarseFactor>(blockIdx.x, input, buffer_smem);
    __syncthreads();
    // Scan thread subsegment
    auto thread_segment_ptr  = buffer_smem.data() + threadIdx.x * CoarseFactor;
    auto thread_segment_smem = make_span<CoarseFactor>(thread_segment_ptr);
    block_scan_multi_values(thread_segment_smem);
    __syncthreads();
    // Save block's partial sum
    if (threadIdx.x == BlockDim - 1) {
        partial_sums[blockIdx.x] = buffer_smem[CoarseFactor * BlockDim - 1];
    }
    // Write output
    store_data_to_gmem<CoarseFactor>(blockIdx.x, buffer_smem, output);
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and register tiling - Strategy: Scan-Scan-Accumulate

inline constexpr int CoarseFactorTiling = 8;

__global__
void scan_with_register_tiling_kernel(span_in<float>  input,
                                      span_out<float> output,
                                      span_out<float> partial_sums) {
    __shared__ array_t<CoarseFactorTiling * BlockDim> buffer_smem;
    // Load data to shared memory
    load_data_to_smem<CoarseFactorTiling>(blockIdx.x, input, buffer_smem);
    __syncthreads();
    // Scan thread subsegment
    auto thread_segment_ptr  = buffer_smem.data() + threadIdx.x * CoarseFactorTiling;
    auto thread_segment_smem = make_span<CoarseFactorTiling>(thread_segment_ptr);
    auto buffer_reg          = block_scan_multi_values_on_registers(thread_segment_smem);
    #pragma unroll
    for (int c = 0; c < CoarseFactorTiling; ++c) {
        thread_segment_smem[c] = buffer_reg[c];
    }
    __syncthreads();
    // Save block's partial sum
    if (threadIdx.x == BlockDim - 1) {
        partial_sums[blockIdx.x] = buffer_smem.back(); // last element
    }
    // Write output
    store_data_to_gmem<CoarseFactorTiling>(blockIdx.x, buffer_smem, output);
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel single pass - Strategy: Scan-Scan-Accumulate

__global__
void scan_single_pass_kernel(span_in<float>  input,
                             span_out<float> output,
                             span_out<float> partial_sums,
                             span_out<int>   block_counter,
                             span_out<int>   flags) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    __shared__ array_t<CoarseFactorTiling * BlockDim> buffer_smem;
    __shared__ int                                    block_id_smem;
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
    auto buffer_reg          = block_scan_multi_values_on_registers(thread_segment_smem);
    // Scan block partial sums
    auto prev_block_partial_sum = inter_block_scan(buffer_reg.back() /*last element*/, BlockDim - 1,
                                                   block_id, partial_sums, flags);
    // Add previous block's partial sum
    #pragma unroll
    for (int c = 0; c < CoarseFactorTiling; ++c) {
        thread_segment_smem[c] = buffer_reg[c] + prev_block_partial_sum;
    }
    __syncthreads();
    // Write output
    store_data_to_gmem<CoarseFactorTiling>(block_id, buffer_smem, output);
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel single pass with sleep - Strategy: Scan-Scan-Accumulate

__device__ __forceinline__
float inter_block_scan_with_sleep(float           value,
                                  int             block_id,
                                  span_out<float> partial_sums,
                                  span_out<int>   flags) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    __shared__ float prev_block_partial_sum_smem;
    if (threadIdx.x == blockDim.x - 1) {
        if (block_id > 0) {
            atomic_ref_t prev_flag_atomic_ref{flags[block_id - 1]};
            // Wait for previous block to pass partial sum
            int sleep_time = 8;
            while (prev_flag_atomic_ref.load(cuda::memory_order_acquire) == 0) {
                __nanosleep(sleep_time);
                if (sleep_time < 256) {
                    sleep_time *= 2;
                }
            }
            // Read the previous block's partial sum
            prev_block_partial_sum_smem = partial_sums[block_id - 1];
        }
        else {
            prev_block_partial_sum_smem = 0;
        }
        // Write this block's partial sum
        partial_sums[block_id] = prev_block_partial_sum_smem + value;
        // Set this block's flag
        atomic_ref_t{flags[block_id]}.fetch_add(1, cuda::memory_order_release);
    }
    __syncthreads();
    return prev_block_partial_sum_smem;
}

__global__
void scan_single_pass_with_sleep_kernel(span_in<float>  input,
                                        span_out<float> output,
                                        span_out<float> partial_sums,
                                        span_out<int>   block_counter,
                                        span_out<int>   flags) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    __shared__ array_t<CoarseFactorTiling * BlockDim> buffer_smem;
    __shared__ int                                    block_id_smem;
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
    auto buffer_reg          = block_scan_multi_values_on_registers(thread_segment_smem);
    // Scan block partial sums
    auto prev_block_partial_sum = inter_block_scan_with_sleep(buffer_reg.back() /* last element */,
                                                              block_id, partial_sums, flags);

    #pragma unroll
    for (int c = 0; c < CoarseFactorTiling; ++c) {
        thread_segment_smem[c] = buffer_reg[c] + prev_block_partial_sum;
    }
    __syncthreads();
    // Write output
    store_data_to_gmem<CoarseFactorTiling>(block_id, buffer_smem, output);
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel single pass with decoupled look-back - Strategy: Scan-Scan-Accumulate

enum class Flag { SumUnavailable = 0, SumAvailable = 1, ScannedSumAvailable = 2 };

struct FlaggedSum {
    Flag  flag;
    float sum;
};

__device__ __forceinline__
float inter_block_scan_decoupled(float value, int block_id, span_out<uint64_t> flagged_sums) {
    using atomic_ref_t           = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
    using atomic_ref_smem_t      = cuda::atomic_ref<int, cuda::thread_scope_block>;
    using atomic_ref_data_smem_t = cuda::atomic_ref<float, cuda::thread_scope_block>;
    __shared__ int   latest_scanned_id_smem;
    __shared__ float prev_block_partial_sum_smem;
    // Broadcast the block's sum
    if (threadIdx.x == BlockDim - 1) {
        FlaggedSum flagged_sum{Flag::SumAvailable, value};
        auto       combined = cuda::std::bit_cast<uint64_t>(flagged_sum);
        atomic_ref_t{flagged_sums[block_id]}.exchange(combined);
    }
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
            flagged_sum = FlaggedSum{Flag::ScannedSumAvailable, float{}};
        }
        some_sums_unavailable       = __syncthreads_or(flagged_sum.flag == Flag::SumUnavailable);
        some_scanned_sums_available = __syncthreads_or(flagged_sum.flag ==
                                                       Flag::ScannedSumAvailable);
    } while (some_sums_unavailable || !some_scanned_sums_available);

    // Add sums starting with the latest block with a scanned sum
    if (threadIdx.x == 0) {
        latest_scanned_id_smem      = 0;
        prev_block_partial_sum_smem = float{};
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
    if (threadIdx.x == BlockDim - 1) {
        FlaggedSum flagged_sum{Flag::ScannedSumAvailable, prev_block_partial_sum_smem + value};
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
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    __shared__ array_t<CoarseFactorTiling * BlockDim> buffer_smem;
    __shared__ int                                    block_id_smem;
    if (threadIdx.x == 0) {
        block_id_smem = atomic_ref_t{block_counter[0]}.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();
    auto block_id = block_id_smem;
    load_data_to_smem<CoarseFactorTiling>(block_id, input, buffer_smem);
    __syncthreads();
    // Scan thread subsegment
    auto thread_segment_ptr  = buffer_smem.data() + threadIdx.x * CoarseFactorTiling;
    auto thread_segment_smem = make_span<CoarseFactorTiling>(thread_segment_ptr);
    auto buffer_reg          = block_scan_multi_values_on_registers(thread_segment_smem);
    // Scan block partial sums
    auto prev_block_partial_sum = inter_block_scan_decoupled(buffer_reg[CoarseFactorTiling - 1],
                                                             block_id, flagged_sums);
    // Add previous block's partial sum
    #pragma unroll
    for (int c = 0; c < CoarseFactorTiling; ++c) {
        thread_segment_smem[c] = buffer_reg[c] + prev_block_partial_sum;
    }
    __syncthreads();
    // Write output
    store_data_to_gmem<CoarseFactorTiling>(block_id, buffer_smem, output);
}

} // namespace inclusive_scan::kogge_stone::scan_scan_accumulate
