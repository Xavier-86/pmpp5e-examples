// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "mdspan_utils.hpp" // mdspan_2D_in

#include <algorithm>          // std::min
#include <cstdint>            // uint8_t
#include <cuda/std/algorithm> // cuda::std::min

inline constexpr int BlurSize   = 1;
inline constexpr int FilterSize = (2 * BlurSize + 1) * (2 * BlurSize + 1);

using pixel_t                   = uint8_t;
using image_in_t                = mdspan_2D_in<pixel_t>;
using image_out_t               = mdspan_2D_out<pixel_t>;

inline void blur_cpu(image_in_t image, image_out_t blurred) {
    auto height = image.extent(0);
    auto width  = image.extent(1);
    for (int out_row = 0; out_row < height; ++out_row) {
        for (int out_col = 0; out_col < width; ++out_col) {
            int  average   = 0;
            auto row_start = std::max(out_row - BlurSize, 0);
            auto row_end   = std::min(out_row + BlurSize + 1, height);
            auto col_start = std::max(out_col - BlurSize, 0);
            auto col_end   = std::min(out_col + BlurSize + 1, width);
            for (auto in_row = row_start; in_row < row_end; ++in_row) {
                for (auto in_col = col_start; in_col < col_end; ++in_col) {
                    average += image(in_row, in_col);
                }
            }
            blurred(out_row, out_col) = static_cast<pixel_t>(average / FilterSize);
        }
    }
}

__global__
void blur_kernel(image_in_t image, image_out_t blurred) {
    int  out_row = blockIdx.y * blockDim.y + threadIdx.y;
    int  out_col = blockIdx.x * blockDim.x + threadIdx.x;
    auto height  = image.extent(0);
    auto width   = image.extent(1);
    if (out_row < height && out_col < width) {
        int  average   = 0;
        auto row_start = cuda::std::max(out_row - BlurSize, 0);
        auto row_end   = cuda::std::min(out_row + BlurSize + 1, height);
        auto col_start = cuda::std::max(out_col - BlurSize, 0);
        auto col_end   = cuda::std::min(out_col + BlurSize + 1, width);
        for (auto in_row = row_start; in_row < row_end; ++in_row) {
            for (auto in_col = col_start; in_col < col_end; ++in_col) {
                average += image(in_row, in_col);
            }
        }
        blurred(out_row, out_col) = static_cast<pixel_t>(average / FilterSize);
    }
}
