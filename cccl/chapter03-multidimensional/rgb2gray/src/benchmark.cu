// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // reduce_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_mdspan

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

void rgb2gray_kernel_benchmark(nvbench::state& state) {
    auto                           size       = state.get_int64("Size"); // 2^7 to 2^12
    auto                           image_size = size * size;
    thrust::device_vector<pixel_t> d_red(image_size);
    thrust::device_vector<pixel_t> d_green(image_size);
    thrust::device_vector<pixel_t> d_blue(image_size);
    thrust::device_vector<pixel_t> d_gray(image_size);

    dim3 num_threads_per_block(16, 16);
    dim3 num_blocks(cuda::ceil_div(size, num_threads_per_block.x),
                    cuda::ceil_div(size, num_threads_per_block.y));
    state.add_global_memory_reads<pixel_t>(image_size * 3);
    state.add_global_memory_writes<pixel_t>(image_size);
    state.exec([&](nvbench::launch&) {
        rgb2gray_kernel<<<num_blocks, num_threads_per_block>>>(
            to_mdspan(d_red, size, size), to_mdspan(d_green, size, size),
            to_mdspan(d_blue, size, size), to_mdspan(d_gray, size, size));
    });
}
NVBENCH_BENCH(rgb2gray_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 12))
    .set_stopping_criterion("fixed");
