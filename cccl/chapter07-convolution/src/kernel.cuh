// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "mdspan_utils.hpp" // mdspan_2D_in

inline constexpr int FilterRadius = 2;
inline constexpr int FilterDim    = FilterRadius * 2 + 1;
inline constexpr int OutTileDim   = 32;

using filter_t = cuda::std::mdspan<float, cuda::std::extents<int, FilterDim, FilterDim>>;

//-------------------------------------------------------------------------------------------------
// CPU Convolution

inline void
convolution_cpu(filter_t filter, mdspan_2D_in<float> input, mdspan_2D_out<float> output) {
    auto height = input.extent(0);
    auto width  = input.extent(1);
    for (int out_row = 0; out_row < height; ++out_row) {
        for (int out_col = 0; out_col < width; ++out_col) {
            float sum = 0.0f;
            for (int filter_row = 0; filter_row < FilterDim; ++filter_row) {
                for (int filter_col = 0; filter_col < FilterDim; ++filter_col) {
                    auto in_row = out_row - FilterRadius + filter_row;
                    auto in_col = out_col - FilterRadius + filter_col;
                    if (in_row >= 0 && in_row < height && in_col >= 0 && in_col < width) {
                        sum += filter(filter_row, filter_col) * input(in_row, in_col);
                    }
                }
            }
            output(out_row, out_col) = sum;
        }
    }
}

//-------------------------------------------------------------------------------------------------
// GPU Convolution

__constant__ float filter_cmem[FilterDim][FilterDim];

__global__
void convolution_kernel(mdspan_2D_in<float> input, mdspan_2D_out<float> output) {
    int  out_row = blockIdx.y * blockDim.y + threadIdx.y;
    int  out_col = blockIdx.x * blockDim.x + threadIdx.x;
    auto height  = input.extent(0);
    auto width   = input.extent(1);
    if (out_row < height && out_col < width) {
        float sum = 0.0f;
        for (int filter_row = 0; filter_row < FilterDim; ++filter_row) {
            for (int filter_col = 0; filter_col < FilterDim; ++filter_col) {
                auto in_row = out_row - FilterRadius + filter_row;
                auto in_col = out_col - FilterRadius + filter_col;
                if (in_row >= 0 && in_row < height && in_col >= 0 && in_col < width) {
                    sum += filter_cmem[filter_row][filter_col] * input(in_row, in_col);
                }
            }
        }
        output(out_row, out_col) = sum;
    }
}
