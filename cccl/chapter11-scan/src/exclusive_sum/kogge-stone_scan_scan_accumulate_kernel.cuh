// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "scan_common.cuh" // array_t
#include "span_utils.hpp"  // span_in

#include <cuda/std/span> // cuda::std::span

inline void exclusive_scan_cpu(span_in<float> input, span_out<float> output) {
    output[0] = 0.0f;
    for (size_t i = 1; i < input.size(); ++i) {
        output[i] = output[i - 1] + input[i - 1];
    }
}

/**************************************************************************************************
 * Strategy: Scan-Scan-Accumulate
 *************************************************************************************************/

namespace exclusive_scan::kogge_stone::scan_scan_accumulate {

__global__
void propagate_add_kernel(span_in<float> partial_sums, span_out<float> output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0) {
        output[i] += partial_sums[blockIdx.x];
    }
}

//-------------------------------------------------------------------------------------------------
// Exclusive scan kernel with double-buffering - Strategy: Scan-Scan-Accumulate

__global__
void scan_double_buffering_kernel(span_in<float>  input,
                                  span_out<float> output,
                                  span_out<float> partial_sums) {
    __shared__ array_t<BlockDim> buffer1_smem;
    __shared__ array_t<BlockDim> buffer2_smem;
    cuda::std::span              input_smem(buffer1_smem);
    cuda::std::span              output_smem(buffer2_smem);
    int                          i = blockIdx.x * blockDim.x + threadIdx.x;
    input_smem[threadIdx.x]        = (threadIdx.x == 0) ? 0.0f : input[i - 1];
    __syncthreads();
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
        partial_sums[blockIdx.x] = input_smem[threadIdx.x] + input[i];
    }
    output[i] = input_smem[threadIdx.x];
}

} // namespace exclusive_scan::kogge_stone::scan_scan_accumulate
