// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp" // span_in

#include <cuda/std/utility> // cuda::std::swap

inline void sort_cpu(span_out<float> data) {
    if (data.size() == 1) {
        return;
    }
    auto reorder_sweep = [=](auto start) {
        bool has_changed = false;
        for (auto i = start; i < data.size() - 1; i += 2) {
            if (data[i] > data[i + 1]) {
                cuda::std::swap(data[i], data[i + 1]);
                has_changed = true;
            }
        }
        return has_changed;
    };
    bool sweep0 = false;
    bool sweep1 = false;
    do {
        sweep0 = reorder_sweep(0);
        sweep1 = reorder_sweep(1);
    } while (sweep0 || sweep1);
}

//-------------------------------------------------------------------------------------------------
// Sort

__global__
void sort_kernel(span_out<float> data, span_out<bool> has_changed, bool is_odd_step) {
    int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x) + is_odd_step;
    if (i < data.size() - 1) {
        if (data[i] > data[i + 1]) {
            cuda::std::swap(data[i], data[i + 1]);
            has_changed[0] = true;
        }
    }
}
