// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "mdspan_utils.hpp" // mdspan_2D_in, mdspan_2D_out

#include <cuda/cmath> // cuda::ceil_div

template <typename T, typename E, typename L1, typename L2, typename A>
__host__ __device__ __forceinline__
auto     convolutional_layer_filter(cuda::std::mdspan<T, E, L1, A> input_map,
                                    cuda::std::mdspan<T, E, L2, A> weights) {
    float sum = 0.0f;
    for (int c = 0; c < weights.extent(0); c++) {         // for each sample in the batch
        for (int p = 0; p < weights.extent(1); p++) {     // for each output feature map
            for (int q = 0; q < weights.extent(2); q++) { // for each output element
                sum += input_map(c, p, q) * weights(c, p, q);
            }
        }
    }
    return sum;
}

//-------------------------------------------------------------------------------------------------
// Convolutional layer CPU

inline void convolutional_layer_cpu(mdspan_4D_in<float>  input_map,
                                    mdspan_4D_in<float>  weights,
                                    mdspan_4D_out<float> output_map) {
    using cuda::std::submdspan;
    using cuda::std::tuple;
    for (int n = 0; n < output_map.extent(0); n++) {         // for each sample in the batch
        for (int m = 0; m < output_map.extent(1); m++) {     // for each output feature map
            for (int h = 0; h < output_map.extent(2); h++) { // for each output element
                for (int w = 0; w < output_map.extent(3); w++) {
                    tuple h_to_end{h, input_map.extent(2)};
                    tuple w_to_end{w, input_map.extent(3)};
                    auto  input_map_sub    = submdspan(input_map, n, Full, h_to_end, w_to_end);
                    auto  weights_sub      = submdspan(weights, m, Full, Full, Full);
                    output_map(n, m, h, w) = convolutional_layer_filter(input_map_sub, weights_sub);
                }
            }
        }
    }
}

//-------------------------------------------------------------------------------------------------
// Convolutional layer GEMM kernel

inline constexpr int TileWidth = 16;

__global__
void convolutional_layer_gemm_kernel(mdspan_4D_in<float>  input_map,
                                     mdspan_2D_in<float>  weights,
                                     int                  filter_size,
                                     int                  output_map_width,
                                     mdspan_3D_out<float> output_map) {
    __shared__ float weight_smem[TileWidth][TileWidth];
    __shared__ float input_smem[TileWidth][TileWidth];
    int              batch_idx     = blockIdx.z;
    int              tx            = threadIdx.x;
    int              ty            = threadIdx.y;
    auto             row           = blockIdx.y * TileWidth + ty;
    auto             col           = blockIdx.x * TileWidth + tx;
    float            output_value  = 0.0f;
    int              filter2D_size = filter_size * filter_size;
    auto             num_phases    = cuda::ceil_div(weights.extent(1), TileWidth);
    // if the full channels (C * K * K) is larger than the tile, we need multiple phases
    for (int phase = 0; phase < num_phases; ++phase) {
        auto linear_idx_x             = phase * TileWidth + tx;
        bool is_valid1                = row < weights.extent(0) && linear_idx_x < weights.extent(1);
        weight_smem[ty][tx]           = (is_valid1) ? weights(row, linear_idx_x) : 0.0f;

        auto linear_idx_y             = phase * TileWidth + ty;
        auto channel_idx              = linear_idx_y / filter2D_size;
        auto inner_channel_linear_idx = linear_idx_y % filter2D_size;
        auto filter_step_offset_row   = col / output_map_width;
        auto filter_step_offset_col   = col % output_map_width;
        auto inner_channel_row = inner_channel_linear_idx / filter_size + filter_step_offset_row;
        auto inner_channel_col = inner_channel_linear_idx % filter_size + filter_step_offset_col;
        bool is_valid2         = channel_idx < input_map.extent(1) &&
                         /*   */ inner_channel_row < input_map.extent(2) &&
                         /*   */ inner_channel_col < input_map.extent(3);
        input_smem[ty][tx] = (is_valid2) ? input_map(batch_idx, channel_idx, inner_channel_row,
                                                     inner_channel_col)
                                         : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TileWidth; ++k) {
            output_value += weight_smem[ty][k] * input_smem[k][tx];
        }
        __syncthreads();
    }
    if (row < output_map.extent(1) && col < output_map.extent(2)) {
        output_map(batch_idx, row, col) = output_value;
    }
}
