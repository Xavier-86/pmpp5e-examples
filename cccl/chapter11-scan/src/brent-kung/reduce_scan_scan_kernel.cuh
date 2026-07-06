// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "brent-kung_common.cuh" // block_scan_brent_kung
#include "kernel_utils.cuh"      // WarpSize
#include "scan_common.cuh"       // inclusive_scan_thread
#include "span_utils.hpp"        // span_in

#include <cuda/std/span> // cuda::std::span

/**************************************************************************************************
 * Strategy: Reduce-Scan-Scan
 *************************************************************************************************/

namespace inclusive_scan::brent_kung::reduce_scan_scan {

inline constexpr int BlockDimReduce = BlockDim / 2;

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with shared memory - Strategy: Reduce-Scan-Scan

inline constexpr int CoarseFactor = 4;

__global__
void scan_with_register_tiling_kernel(span_in<float>  input,
                                      span_in<float>  partial_sums,
                                      span_out<float> output) {
    __shared__ array_t<CoarseFactor * BlockDim> buffer_smem;
    __shared__ float                            thread_sums_smem[BlockDim];
    // Load data to shared memory
    load_data_to_smem<CoarseFactor>(blockIdx.x, input, buffer_smem);
    __syncthreads();
    // Scan thread subsegment
    auto thread_segment_ptr  = buffer_smem.data() + threadIdx.x * CoarseFactor;
    auto thread_segment_smem = make_span<CoarseFactor>(thread_segment_ptr);
    auto buffer_reg          = inclusive_scan_thread(thread_segment_smem);
    // Block-wide scan of thread sums
    auto thread_sum = buffer_reg.back(); // last element
    // Collect thread partial sums
    thread_sums_smem[threadIdx.x] = block_scan_brent_kung(thread_sum);
    __syncthreads();
    // Add previous thread's partial sums
    if (threadIdx.x > 0) {
        auto prev_thread_partial_sum = thread_sums_smem[threadIdx.x - 1];
        #pragma unroll
        for (int c = 0; c < CoarseFactor; ++c) {
            buffer_reg[c] += prev_thread_partial_sum;
        }
    }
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

} // namespace inclusive_scan::brent_kung::reduce_scan_scan
