// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // reduce_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_span

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

inline constexpr int num_threads_per_block = BlockDim;

//-------------------------------------------------------------------------------------------------
// reduce kernel with atomic operations

void reduce_atomic_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto                         num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block);
    state.add_global_memory_reads<float>(num_items);
    state.exec([&](nvbench::launch&) {
        reduce_atomic_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                    to_span(d_output));
    });
}
NVBENCH_BENCH(reduce_atomic_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// reduce kernel with tree computation

void reduce_tree_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
    state.add_global_memory_reads<float>(num_items);
    state.exec([&](nvbench::launch&) {
        reduce_tree_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                  to_span(d_output));
    });
}
NVBENCH_BENCH(reduce_tree_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// reduce kernel with divergence

void reduce_divergence_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
    state.add_global_memory_reads<float>(num_items);
    state.exec([&](nvbench::launch&) {
        reduce_divergence_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                        to_span(d_output));
    });
}
NVBENCH_BENCH(reduce_divergence_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// reduce kernel with shared memory

void reduce_smem_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
    state.add_global_memory_reads<float>(num_items);
    state.exec([&](nvbench::launch&) {
        reduce_smem_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                  to_span(d_output));
    });
}
NVBENCH_BENCH(reduce_smem_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// reduce kernel with warp shuffle

void reduce_warp_shuffle_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
    state.add_global_memory_reads<float>(num_items);
    state.exec([&](nvbench::launch&) {
        reduce_warp_shuffle_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                          to_span(d_output));
    });
}
NVBENCH_BENCH(reduce_warp_shuffle_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// reduce kernel two-stage with warp shuffle

void reduce_two_stage_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
    state.add_global_memory_reads<float>(num_items);
    state.exec([&](nvbench::launch&) {
        reduce_two_stage_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                       to_span(d_output));
    });
}
NVBENCH_BENCH(reduce_two_stage_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// reduce kernel two-stage with coarsening

void reduce_coarse_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2 * CoarseFactor);
    state.add_global_memory_reads<float>(num_items);
    state.exec([&](nvbench::launch&) {
        reduce_coarse_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                    to_span(d_output));
    });
}
NVBENCH_BENCH(reduce_coarse_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// reduce kernel one-stage with coarsening and warp shuffle

void reduce_one_stage_smem_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2 * CoarseFactor);
    state.add_global_memory_reads<float>(num_items);
    state.exec([&](nvbench::launch&) {
        reduce_one_stage_smem_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                            to_span(d_output));
    });
}
NVBENCH_BENCH(reduce_one_stage_smem_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// thrust::reduce

void reduce_thrust_device_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    state.add_global_memory_reads<float>(num_items);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        thrust::reduce(thrust::cuda::par, d_input.begin(), d_input.end(), 0.0f);
    });
}
NVBENCH_BENCH(reduce_thrust_device_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// CUB Reduction

void reduce_cub_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(1, 0.0f);
    auto                         d_input_ptr        = thrust::raw_pointer_cast(d_input.data());
    auto                         d_output_ptr       = thrust::raw_pointer_cast(d_output.data());
    size_t                       temp_storage_bytes = 0;
    cub::DeviceReduce::Sum(nullptr, temp_storage_bytes, d_input_ptr, d_output_ptr, num_items);
    thrust::device_vector<std::byte> d_temp_storage(temp_storage_bytes);
    auto d_temp_storage_ptr = thrust::raw_pointer_cast(d_temp_storage.data());
    state.add_global_memory_reads<float>(num_items);

    state.exec([&](nvbench::launch&) {
        cub::DeviceReduce::Sum(d_temp_storage_ptr, temp_storage_bytes, d_input_ptr, d_output_ptr,
                               num_items);
    });
}
NVBENCH_BENCH(reduce_cub_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");
