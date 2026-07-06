// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // stencil_kernel
#include "mdspan_utils.hpp"  // to_mdspan
#include "nvbench_utils.hpp" // stopping_criterion("fixed");

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

//------------------------------------------------------------------------------------------------
// STENCIL KERNEL (no shared memory)

void stencil_kernel_benchmark(nvbench::state& state) {
    auto                         N    = state.get_int64("Size"); // 2^7 to 2^10
    auto                         size = N * N * N;
    thrust::device_vector<float> d_input(size, 3.14f);
    thrust::device_vector<float> d_output(size);
    dim3                         num_threads_per_block(BlockDim, BlockDim, BlockDim);
    auto                         num_blocks_1D = cuda::ceil_div(N, BlockDim);
    dim3                         num_blocks(num_blocks_1D, num_blocks_1D, num_blocks_1D);
    state.add_global_memory_reads<float>(size);
    state.add_global_memory_writes<float>(size);
    state.exec([&](nvbench::launch&) {
        stencil_kernel<<<num_blocks, num_threads_per_block>>>(to_mdspan(d_input, N, N, N),
                                                              to_mdspan(d_output, N, N, N));
    });
}
NVBENCH_BENCH(stencil_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 10))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// STENCIL KERNEL WITH SHARED MEMORY

void stencil_smem_kernel_benchmark(nvbench::state& state) {
    auto                         N    = state.get_int64("Size"); // 2^7 to 2^10
    auto                         size = N * N * N;
    thrust::device_vector<float> d_input(size, 3.14f);
    thrust::device_vector<float> d_output(size);
    dim3                         num_threads_per_block(BlockDim, BlockDim, BlockDim);
    auto                         num_blocks_1D = cuda::ceil_div(N, OutTileDim);
    dim3                         num_blocks(num_blocks_1D, num_blocks_1D, num_blocks_1D);
    state.add_global_memory_reads<float>(size);
    state.add_global_memory_writes<float>(size);
    state.exec([&](nvbench::launch&) {
        stencil_smem_kernel<<<num_blocks, num_threads_per_block>>>(to_mdspan(d_input, N, N, N),
                                                                   to_mdspan(d_output, N, N, N));
    });
}
NVBENCH_BENCH(stencil_smem_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 10))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// STENCIL KERNEL WITH SHARED MEMORY AND COARSENING

void stencil_smem_coarsening_kernel_benchmark(nvbench::state& state) {
    auto                         N    = state.get_int64("Size"); // 2^7 to 2^10
    auto                         size = N * N * N;
    thrust::device_vector<float> d_input(size, 3.14f);
    thrust::device_vector<float> d_output(size);
    dim3                         num_threads_per_block(BlockDimCoarse, BlockDimCoarse);
    auto                         num_blocks_1D = cuda::ceil_div(N, OutTileDimCoarse);
    dim3                         num_blocks(num_blocks_1D, num_blocks_1D, num_blocks_1D);
    state.add_global_memory_reads<float>(size);
    state.add_global_memory_writes<float>(size);
    state.exec([&](nvbench::launch&) {
        stencil_smem_coarsening_kernel<<<num_blocks, num_threads_per_block>>>(
            to_mdspan(d_input, N, N, N), to_mdspan(d_output, N, N, N));
    });
}
NVBENCH_BENCH(stencil_smem_coarsening_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 10))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// STENCIL KERNEL WITH SHARED MEMORY AND REGISTER COARSENING

void stencil_smem_reg_coarsening_kernel_benchmark(nvbench::state& state) {
    auto                         N    = state.get_int64("Size"); // 2^7 to 2^10
    auto                         size = N * N * N;
    thrust::device_vector<float> d_input(size, 3.14f);
    thrust::device_vector<float> d_output(size);
    dim3                         num_threads_per_block(BlockDimCoarse, BlockDimCoarse);
    auto                         num_blocks_1D = cuda::ceil_div(N, OutTileDimCoarse);
    dim3                         num_blocks(num_blocks_1D, num_blocks_1D, num_blocks_1D);
    state.add_global_memory_reads<float>(size);
    state.add_global_memory_writes<float>(size);
    state.exec([&](nvbench::launch&) {
        stencil_smem_reg_coarsening_kernel<<<num_blocks, num_threads_per_block>>>(
            to_mdspan(d_input, N, N, N), to_mdspan(d_output, N, N, N));
    });
}
NVBENCH_BENCH(stencil_smem_reg_coarsening_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 10))
    .set_stopping_criterion("fixed");
