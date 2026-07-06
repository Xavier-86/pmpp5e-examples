// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // matrix_multiplication_kernel
#include "mdspan_utils.hpp"  // to_mdspan
#include "nvbench_utils.hpp" // stopping_criterion("fixed");

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

void matrix_multiplication_kernel_benchmark(nvbench::state& state) {
    auto                         N = state.get_int64("N"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    dim3                         num_threads_per_block(32, 32);
    dim3                         num_blocks(cuda::ceil_div(N, num_threads_per_block.x),
                                            cuda::ceil_div(N, num_threads_per_block.y));
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec([&](nvbench::launch&) {
        matrix_multiplication_kernel<<<num_blocks, num_threads_per_block>>>(
            to_mdspan(d_A, N, N), to_mdspan(d_B, N, N), to_mdspan(d_C, N, N));
    });
}
NVBENCH_BENCH(matrix_multiplication_kernel_benchmark)
    .add_int64_power_of_two_axis("N", nvbench::range(7, 10))
    .set_stopping_criterion("fixed");

void matrix_multiplication_tiling_kernel_benchmark(nvbench::state& state) {
    auto                         N = state.get_int64("N"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    dim3                         num_threads_per_block(32, 32);
    dim3                         num_blocks(cuda::ceil_div(N, num_threads_per_block.x),
                                            cuda::ceil_div(N, num_threads_per_block.y));
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec([&](nvbench::launch&) {
        matrix_multiplication_tiling_kernel<<<num_blocks, num_threads_per_block>>>(
            to_mdspan(d_A, N, N), to_mdspan(d_B, N, N), to_mdspan(d_C, N, N));
    });
}
NVBENCH_BENCH(matrix_multiplication_tiling_kernel_benchmark)
    .add_int64_power_of_two_axis("N", nvbench::range(7, 10))
    .set_stopping_criterion("fixed");
