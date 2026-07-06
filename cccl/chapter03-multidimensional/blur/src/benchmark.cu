// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // blur_kernel
#include "mdspan_utils.hpp"  // to_mdspan
#include "nvbench_utils.hpp" // stopping_criterion("fixed");

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

void blur_kernel_benchmark(nvbench::state& state) {
    auto                           size       = state.get_int64("Size"); // 2^7 to 2^12
    auto                           image_size = size * size;
    thrust::device_vector<pixel_t> d_image(image_size, 123);
    thrust::device_vector<pixel_t> d_blurred(image_size, 123);
    dim3                           num_threads_per_block(16, 16);
    dim3                           num_blocks(cuda::ceil_div(size, num_threads_per_block.x),
                                              cuda::ceil_div(size, num_threads_per_block.y));
    state.add_global_memory_reads<pixel_t>(image_size);
    state.add_global_memory_writes<pixel_t>(image_size);
    state.exec([&](nvbench::launch&) {
        blur_kernel<<<num_blocks, num_threads_per_block>>>(to_mdspan(d_image, size, size),
                                                           to_mdspan(d_blurred, size, size));
    });
}
NVBENCH_BENCH(blur_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 12))
    .set_stopping_criterion("fixed");
