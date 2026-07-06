// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "scan_common.cuh"

#include <cuda/warp> // cuda::device::warp_shuffle_up

namespace inclusive_scan::brent_kung {

__device__ __forceinline__
float warp_scan_brent_kung(float value) {
    #pragma unroll
    for (int stride = 1; stride <= WarpSize / 2; stride *= 2) {
        float leftVal = cuda::device::warp_shuffle_up(value, stride);
        if ((lane_id() + 1) % (2 * stride) == 0) {
            value += leftVal;
        }
    }
    #pragma unroll
    for (int stride = WarpSize / 4; stride >= 1; stride /= 2) {
        float leftVal = cuda::device::warp_shuffle_up(value, stride);
        if (lane_id() >= stride && (lane_id() + 1 - stride) % (2 * stride) == 0) {
            value += leftVal;
        }
    }
    return value;
}

__device__ __forceinline__
float block_scan_brent_kung(float value) {
    __shared__ array_t<NumWarps> warp_sums;
    // Warp-level scan
    auto partial_sum = warp_scan(value);
    // Collect warp partial sums
    if (lane_id() == WarpSize - 1) {
        warp_sums[warp_id()] = partial_sum;
    }
    __syncthreads();
    // Scan warp partial sums
    if (warp_id() == 0) {
        auto warp_sum         = (threadIdx.x < NumWarps) ? warp_sums[threadIdx.x] : 0.0f;
        auto warp_partial_sum = warp_scan(warp_sum);
        if (threadIdx.x < NumWarps) {
            warp_sums[threadIdx.x] = warp_partial_sum;
        }
    }
    __syncthreads();
    // Add previous warp's partial sum
    if (warp_id() > 0) {
        partial_sum += warp_sums[warp_id() - 1];
    }
    return partial_sum;
}

} // namespace inclusive_scan::brent_kung
