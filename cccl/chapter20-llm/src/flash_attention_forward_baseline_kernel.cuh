// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

//=================================================================================================
// BASELINE VERSION WITH MM AND SOFTMAX IN SEPARATE KERNELS

#pragma once

#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "kernel_utils.cuh" // lane_id, warp_id
#include "mdspan_utils.hpp" // mdspan_2D_in

#include <cub/cub.cuh>         // cub::BlockReduce
#include <cuda/cmath>          // cuda::ceil_div
#include <cuda/std/functional> // cuda::std::plus
#include <cuda/std/limits>     // cuda::std::numeric_limits
#include <cuda/std/linalg>     // cuda::std::scaled
#include <cuda/std/mdspan>     // cuda::std::mdspan

namespace baseline {

template <typename mdspanA, typename mdspanB>
__global__
void matrix_multiplication_kernel(mdspanA A, mdspanB B, mdspan_2D_out<float> C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < C.extent(0) && col < C.extent(1)) {
        float sum = 0.0f;
        for (int k = 0; k < A.extent(1); k++) {
            sum += A(row, k) * B(k, col);
        }
        C(row, col) = sum;
    }
}

template <int BlockSize>
__device__ __forceinline__
auto block_reduce_max(float value) {
    using BlockReduce = cub::BlockReduce<float, BlockSize>;
    using TempStorage = typename BlockReduce::TempStorage;
    __shared__ TempStorage temp_storage;
    __shared__ float       max_value_smem;
    BlockReduce            block_reduce{temp_storage};
    auto                   max_thread0 = block_reduce.Reduce(value, cuda::maximum<>{});
    if (threadIdx.x == 0) {
        max_value_smem = max_thread0;
    }
    __syncthreads();
    return max_value_smem;
}

template <int BlockSize>
__device__ __forceinline__
auto block_reduce_sum(float value) {
    using BlockReduce = cub::BlockReduce<float, BlockSize>;
    using TempStorage = typename BlockReduce::TempStorage;
    __shared__ TempStorage temp_storage;
    __shared__ float       sum_smem;
    BlockReduce            block_reduce{temp_storage};
    auto                   sum_thread0 = block_reduce.Sum(value);
    if (threadIdx.x == 0) {
        sum_smem = sum_thread0;
    }
    __syncthreads();
    return sum_smem;
}

template <int BlockSize>
__global__
void softmax_kernel(mdspan_2D_in<float> S, mdspan_1D_out<float> L, mdspan_2D_out<float> S1) {
    int  row              = blockIdx.x;
    auto max_value_thread = -cuda::std::numeric_limits<float>::infinity();
    for (int col = threadIdx.x; col <= row; col += BlockSize) {
        max_value_thread = cuda::std::max(max_value_thread, S(row, col));
    }
    float max_value_row = block_reduce_max<BlockSize>(max_value_thread);
    float sum_thread    = 0.0f;
    for (int col = threadIdx.x; col <= row; col += BlockSize) {
        sum_thread += cuda::std::exp(S(row, col) - max_value_row);
    }
    float sum_row = block_reduce_sum<BlockSize>(sum_thread);
    for (int col = threadIdx.x; col < S1.extent(1); col += BlockSize) {
        S1(row, col) = (col <= blockIdx.x) ? cuda::std::exp(S(row, col) - max_value_row) / sum_row
                                           : 0.0f;
    }
    if (threadIdx.x == 0) {
        L(row) = sum_row;
    }
}

inline void flash_attention_forward(mdspan_2D_in<float>  Q,
                                    mdspan_2D_in<float>  K,
                                    mdspan_2D_in<float>  V,
                                    mdspan_2D_out<float> S,
                                    mdspan_2D_out<float> O,
                                    mdspan_1D_out<float> L) {
    auto  N                          = Q.extent(0);
    auto  d                          = Q.extent(1);
    float softmax_scale              = 1.0f / cuda::std::sqrt(static_cast<float>(d));

    constexpr int BlockSizeMatrixMul = 16;
    dim3          block_size_matrixmul(BlockSizeMatrixMul, BlockSizeMatrixMul);
    dim3          grid_size_matrixmul1(cuda::ceil_div(N, BlockSizeMatrixMul),
                                       cuda::ceil_div(N, BlockSizeMatrixMul));
    matrix_multiplication_kernel<<<grid_size_matrixmul1, block_size_matrixmul>>>(
        cuda::std::linalg::scaled(softmax_scale, Q), cuda::std::linalg::transposed(K), S);

    constexpr int BlockSizeSoftmax = 256;
    softmax_kernel<BlockSizeSoftmax><<<N, BlockSizeSoftmax>>>(S, L, S);

    dim3 grid_size_matrixmul2(cuda::ceil_div(d, BlockSizeMatrixMul),
                              cuda::ceil_div(N, BlockSizeMatrixMul));
    matrix_multiplication_kernel<<<grid_size_matrixmul2, block_size_matrixmul>>>(S, V, O);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

} // namespace baseline
