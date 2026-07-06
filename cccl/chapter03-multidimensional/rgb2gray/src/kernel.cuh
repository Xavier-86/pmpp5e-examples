// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "mdspan_utils.hpp" // mdspan_2D_in

#include <cstdint> // uint8_t

using pixel_t     = uint8_t;
using image_in_t  = mdspan_2D_in<pixel_t>;
using image_out_t = mdspan_2D_out<pixel_t>;

inline void rgb2gray_cpu(image_in_t red, image_in_t green, image_in_t blue, image_out_t gray) {
    auto height = red.extent(0);
    auto width  = red.extent(1);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            gray(row, col) = red(row, col) * 3 / 10     //
                             + green(row, col) * 6 / 10 //
                             + blue(row, col) / 10;
        }
    }
}

__global__
void rgb2gray_kernel(image_in_t red, image_in_t green, image_in_t blue, image_out_t gray) {
    int  row    = blockIdx.y * blockDim.y + threadIdx.y;
    int  col    = blockIdx.x * blockDim.x + threadIdx.x;
    auto height = red.extent(0);
    auto width  = red.extent(1);
    if (row < height && col < width) {
        gray(row, col) = red(row, col) * 3 / 10     //
                         + green(row, col) * 6 / 10 //
                         + blue(row, col) / 10;
    }
}
