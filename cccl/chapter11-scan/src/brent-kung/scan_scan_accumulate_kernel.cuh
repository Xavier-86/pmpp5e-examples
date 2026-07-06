// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "brent-kung_common.cuh" // block_scan_brent_kung
#include "kernel_utils.cuh"      // WarpSize
#include "span_utils.hpp"        // span_in

/**************************************************************************************************
 * Strategy: Scan-Scan-Accumulate
 *************************************************************************************************/

namespace inclusive_scan::brent_kung::scan_scan_accumulate {

__global__
void propagate_add_kernel_x2(span_in<float> partial_sums, span_out<float> output) {
    int segment = 2 * blockIdx.x * blockDim.x;
    if (blockIdx.x > 0) {
        output[segment + threadIdx.x]            += partial_sums[blockIdx.x - 1];
        output[segment + threadIdx.x + BlockDim] += partial_sums[blockIdx.x - 1];
    }
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel (baseline) - Strategy: Scan-Scan-Accumulate

__global__
void scan_baseline_kernel(span_in<float>  input,
                          span_out<float> output,
                          span_out<float> partial_sums) {
    int  segment                           = 2 * blockIdx.x * blockDim.x;
    auto output_segment                    = output.subspan(segment, 2 * blockDim.x);
    auto input_segment                     = input.subspan(segment, 2 * blockDim.x);
    output_segment[threadIdx.x]            = input_segment[threadIdx.x];
    output_segment[threadIdx.x + BlockDim] = input_segment[threadIdx.x + BlockDim];
    __syncthreads();
    int i = 2 * threadIdx.x + 1;
    // First tree
    for (int stride = 1; stride <= BlockDim; stride *= 2) {
        if ((i + 1) % (2 * stride) == 0) {
            output_segment[i] += output_segment[i - stride];
        }
        __syncthreads();
    }
    // Second tree
    for (int stride = BlockDim / 2; stride >= 1; stride /= 2) {
        if ((i + 1) % (2 * stride) == 0 && i + stride < 2 * BlockDim) {
            output_segment[i + stride] += output_segment[i];
        }
        __syncthreads();
    }
    // Store partial sum
    if (threadIdx.x == 0) {
        partial_sums[blockIdx.x] = output_segment[2 * BlockDim - 1];
    }
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with shared memory - Strategy: Scan-Scan-Accumulate

__global__
void scan_smem_kernel(span_in<float> input, span_out<float> output, span_out<float> partial_sums) {
    __shared__ array_t<2 * BlockDim> buffer_smem;
    int                              segment = 2 * blockIdx.x * blockDim.x;
    buffer_smem[threadIdx.x]                 = input[segment + threadIdx.x];
    buffer_smem[threadIdx.x + BlockDim]      = input[segment + threadIdx.x + BlockDim];
    __syncthreads();
    int i = 2 * threadIdx.x + 1;
    // First tree
    for (int stride = 1; stride <= BlockDim; stride *= 2) {
        if ((i + 1) % (2 * stride) == 0) {
            buffer_smem[i] += buffer_smem[i - stride];
        }
        __syncthreads();
    }
    // Second tree
    for (int stride = BlockDim / 2; stride >= 1; stride /= 2) {
        if ((i + 1) % (2 * stride) == 0 && i + stride < 2 * BlockDim) {
            buffer_smem[i + stride] += buffer_smem[i];
        }
        __syncthreads();
    }
    // Store partial sum
    if (threadIdx.x == 0) {
        partial_sums[blockIdx.x] = buffer_smem[2 * BlockDim - 1];
    }
    // Store output
    output[segment + threadIdx.x]            = buffer_smem[threadIdx.x];
    output[segment + threadIdx.x + BlockDim] = buffer_smem[threadIdx.x + BlockDim];
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with no division - Strategy: Scan-Scan-Accumulate

__global__
void scan_no_div_kernel(span_in<float>  input,
                        span_out<float> output,
                        span_out<float> partial_sums) {
    __shared__ array_t<2 * BlockDim> buffer_smem;
    int                              segment = 2 * blockIdx.x * blockDim.x;
    buffer_smem[threadIdx.x]                 = input[segment + threadIdx.x];
    buffer_smem[threadIdx.x + BlockDim]      = input[segment + threadIdx.x + BlockDim];
    __syncthreads();
    // First tree
    for (int stride = 1; stride <= BlockDim; stride *= 2) {
        int i = (threadIdx.x + 1) * 2 * stride - 1;
        if (i < 2 * BlockDim) {
            buffer_smem[i] += buffer_smem[i - stride];
        }
        __syncthreads();
    }
    // Second tree
    for (int stride = BlockDim / 2; stride >= 1; stride /= 2) {
        int i = (threadIdx.x + 1) * 2 * stride - 1;
        if (i + stride < 2 * BlockDim) {
            buffer_smem[i + stride] += buffer_smem[i];
        }
        __syncthreads();
    }
    // Store partial sum
    if (threadIdx.x == 0) {
        partial_sums[blockIdx.x] = buffer_smem[2 * BlockDim - 1];
    }
    // Store output
    output[segment + threadIdx.x]            = buffer_smem[threadIdx.x];
    output[segment + threadIdx.x + BlockDim] = buffer_smem[threadIdx.x + BlockDim];
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle - Strategy: Scan-Scan-Accumulate

__global__
void propagate_add_kernel(span_in<float> partial_sums, span_out<float> output) {
    int segment = blockIdx.x * blockDim.x;
    if (blockIdx.x > 0) {
        output[segment + threadIdx.x] += partial_sums[blockIdx.x - 1];
    }
}

__global__
void scan_with_warp_shuffle_kernel(span_in<float>  input,
                                   span_out<float> output,
                                   span_out<float> partial_sums) {
    __shared__ array_t<NumWarps> warp_sums;
    int                          segment = blockIdx.x * blockDim.x;
    auto                         value   = input[segment + threadIdx.x];
    // Warp-level scan
    auto partial_sum = warp_scan_brent_kung(value);
    // Collect warp partial sums
    if (lane_id() == WarpSize - 1) {
        warp_sums[warp_id()] = partial_sum;
    }
    __syncthreads();
    // Scan partial sums
    if (warp_id() == 0) {
        auto warp_sum         = (threadIdx.x < NumWarps) ? warp_sums[threadIdx.x] : 0.0f;
        auto warp_partial_sum = warp_scan_brent_kung(warp_sum);
        if (threadIdx.x < NumWarps) {
            warp_sums[threadIdx.x] = warp_partial_sum;
        }
    }
    __syncthreads();
    // Add
    if (warp_id() > 0) {
        partial_sum += warp_sums[warp_id() - 1];
    }
    if (threadIdx.x == BlockDim - 1) {
        partial_sums[blockIdx.x] = partial_sum;
    }
    output[segment + threadIdx.x] = partial_sum;
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and coarsening - Strategy: Scan-Scan-Accumulate

inline constexpr int CoarseFactor = 4;

__global__
void propagate_add_coarsening_kernel(span_in<float> partial_sums, span_out<float> output) {
    int block_segment = CoarseFactor * blockIdx.x * blockDim.x;
    if (blockIdx.x > 0) {
        #pragma unroll
        for (int c = 0; c < CoarseFactor; ++c) {
            output[block_segment + c * BlockDim + threadIdx.x] += partial_sums[blockIdx.x - 1];
        }
    }
}

__global__
void scan_with_coarsening_kernel(span_in<float>  input,
                                 span_out<float> output,
                                 span_out<float> partial_sums) {
    __shared__ array_t<CoarseFactor * BlockDim> buffer_smem;
    __shared__ array_t<BlockDim> thread_sums_smem;
    // Load data to shared memory
    load_data_to_smem<CoarseFactor>(blockIdx.x, input, buffer_smem);
    __syncthreads();
    int  thread_segment      = threadIdx.x * CoarseFactor;
    auto thread_segment_smem = cuda::std::span{buffer_smem}.subspan(thread_segment, CoarseFactor);
    // Scan thread subsegment
    #pragma unroll
    for (int c = 1; c < CoarseFactor; ++c) {
        thread_segment_smem[c] += thread_segment_smem[c - 1];
    }
    // Block-wide scan of thread sums
    auto thread_sum = thread_segment_smem[CoarseFactor - 1];
    // Collect thread partial sums
    thread_sums_smem[threadIdx.x] = block_scan_brent_kung(thread_sum);
    __syncthreads();
    // Add previous thread's partial sums
    if (threadIdx.x > 0) {
        auto prev_partial_sum = thread_sums_smem[threadIdx.x - 1];
        #pragma unroll
        for (int c = 0; c < CoarseFactor; ++c) {
            thread_segment_smem[c] += prev_partial_sum;
        }
    }
    __syncthreads();
    // Save block's partial sum
    if (threadIdx.x == BlockDim - 1) {
        partial_sums[blockIdx.x] = buffer_smem.back(); // last element
    }
    // Write output
    store_data_to_gmem<CoarseFactor>(blockIdx.x, buffer_smem, output);
}

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and register tiling - Strategy: Scan-Scan-Accumulate

__global__
void scan_with_register_tiling_kernel(span_in<float>  input,
                                      span_out<float> output,
                                      span_out<float> partial_sums) {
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
    auto prev_partial_sum = (threadIdx.x > 0) ? thread_sums_smem[threadIdx.x - 1] : 0.0f;
    #pragma unroll
    for (int c = 0; c < CoarseFactor; ++c) {
        thread_segment_smem[c] = buffer_reg[c] + prev_partial_sum;
    }
    __syncthreads();
    // Save block's partial sum
    if (threadIdx.x == BlockDim - 1) {
        partial_sums[blockIdx.x] = buffer_smem.back(); // last element
    }
    // Write output
    store_data_to_gmem<CoarseFactor>(blockIdx.x, buffer_smem, output);
}

} // namespace inclusive_scan::brent_kung::scan_scan_accumulate
