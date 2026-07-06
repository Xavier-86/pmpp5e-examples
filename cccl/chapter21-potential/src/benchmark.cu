// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // potential_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_span

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

//-------------------------------------------------------------------------------------------------
// potential atom centric kernel

void potential_atom_centric_kernel_benchmark(nvbench::state& state) {
    constexpr int                num_threads_per_block = 1024;
    auto                         num_atoms             = state.get_int64("Items");
    auto                         num_points            = 32;
    auto                         energy_grid_size      = num_points * num_points * num_points;
    thrust::device_vector<float> d_Q(num_atoms, 3.14f);
    thrust::device_vector<float> d_X(num_atoms, 3.14f);
    thrust::device_vector<float> d_Y(num_atoms, 3.14f);
    thrust::device_vector<float> d_Z(num_atoms, 3.14f);
    thrust::device_vector<float> d_energy(energy_grid_size, 0.0f);
    auto                         num_blocks = cuda::ceil_div(num_atoms, num_threads_per_block);
    state.add_global_memory_reads<float>(num_atoms * 4);
    state.add_global_memory_writes<float>(energy_grid_size);
    state.exec([&](nvbench::launch&) {
        potential_atom_centric_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_Q), to_span(d_X), to_span(d_Y), to_span(d_Z),
            to_mdspan(d_energy, num_points, num_points, num_points));
    });
}
NVBENCH_BENCH(potential_atom_centric_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(13, 15))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// potential atom centric kernel

void potential_grid_centric_kernel_benchmark(nvbench::state& state) {
    constexpr int num_threads_per_block = 8;
    auto          num_atoms             = state.get_int64("Items");
    auto          num_points            = 32;
    auto          energy_grid_size      = num_points * num_points * num_points;
    auto          num_blocks            = cuda::ceil_div(num_points, num_threads_per_block);
    dim3          num_blocks_3(num_blocks, num_blocks, num_blocks);
    dim3          num_threads_per_block_3(num_threads_per_block, num_threads_per_block,
                                          num_threads_per_block);
    thrust::device_vector<float> d_Q(num_atoms, 3.14f);
    thrust::device_vector<float> d_X(num_atoms, 3.14f);
    thrust::device_vector<float> d_Y(num_atoms, 3.14f);
    thrust::device_vector<float> d_Z(num_atoms, 3.14f);
    thrust::device_vector<float> d_energy(energy_grid_size, 0.0f);
    state.add_global_memory_reads<float>(num_atoms * 4);
    state.add_global_memory_writes<float>(energy_grid_size);
    state.exec([&](nvbench::launch&) {
        potential_grid_centric_kernel<<<num_blocks_3, num_threads_per_block_3>>>(
            to_span(d_Q), to_span(d_X), to_span(d_Y), to_span(d_Z),
            to_mdspan(d_energy, num_points, num_points, num_points));
    });
}
NVBENCH_BENCH(potential_grid_centric_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(13, 15))
    .set_stopping_criterion("fixed");
