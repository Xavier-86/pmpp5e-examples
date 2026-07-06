// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // filter_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_span
#include "thrust/random.h"   // default_random_engine

#include <cub/device/device_select.cuh> // cub::DeviceSelect
#include <cuda/cmath>                   // cuda::ceil_div
#include <nvbench/exec_tag.cuh>         // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>          // nvbench
#include <thrust/device_vector.h>       // thrust::device_vector

struct Pred {
    __host__ __device__ bool operator()(int val) const { return val < 768; }
};

inline constexpr auto pred                 = Pred{};

inline constexpr int num_threads_per_block = 1024;

//-------------------------------------------------------------------------------------------------
// filter kernel (baseline)

void unstable_filter_kernel_benchmark(nvbench::state& state) {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist(0, 1024);
    auto                                  num_items = state.get_int64("Items");
    thrust::host_vector<int>              h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<int> d_input = h_input;
    thrust::device_vector<int> d_count(1);
    thrust::device_vector<int> d_output(num_items);
    auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        thrust::fill(d_count.begin(), d_count.end(), 0);
        timer.start();
        unstable_filter_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        timer.stop();
    });
    state.add_global_memory_reads<int>(num_items * 2);
    state.add_global_memory_writes<int>(d_count[0]);
}
NVBENCH_BENCH(unstable_filter_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with warp coalescing

void unstable_filter_warp_kernel_benchmark(nvbench::state& state) {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist(0, 1024);
    auto                                  num_items = state.get_int64("Items");
    thrust::host_vector<int>              h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<int> d_input = h_input;
    thrust::device_vector<int> d_output(num_items);
    thrust::device_vector<int> d_count(1);
    auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        thrust::fill(d_count.begin(), d_count.end(), 0);
        timer.start();
        unstable_filter_warp_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        timer.stop();
    });
    state.add_global_memory_reads<int>(num_items * 2);
    state.add_global_memory_writes<int>(d_count[0]);
}
NVBENCH_BENCH(unstable_filter_warp_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with cooperative groups

void unstable_filter_cooperative_groups_kernel_benchmark(nvbench::state& state) {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist(0, 1024);
    auto                                  num_items = state.get_int64("Items");
    thrust::host_vector<int>              h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<int> d_input = h_input;
    thrust::device_vector<int> d_output(num_items);
    thrust::device_vector<int> d_count(1);
    auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        thrust::fill(d_count.begin(), d_count.end(), 0);
        timer.start();
        unstable_filter_cooperative_groups_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        timer.stop();
    });
    state.add_global_memory_reads<int>(num_items * 2);
    state.add_global_memory_writes<int>(d_count[0]);
}
NVBENCH_BENCH(unstable_filter_cooperative_groups_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with cooperative groups

void unstable_filter_privatization_kernel_benchmark(nvbench::state& state) {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist(0, 1024);
    auto                                  num_items = state.get_int64("Items");
    thrust::host_vector<int>              h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<int> d_input = h_input;
    thrust::device_vector<int> d_output(num_items);
    thrust::device_vector<int> d_count(1);
    auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        thrust::fill(d_count.begin(), d_count.end(), 0);
        timer.start();
        unstable_filter_privatization_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        timer.stop();
    });
    state.add_global_memory_reads<int>(num_items * 2);
    state.add_global_memory_writes<int>(d_count[0]);
}
NVBENCH_BENCH(unstable_filter_privatization_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with cooperative groups

void unstable_filter_privatization_coarsening_kernel_benchmark(nvbench::state& state) {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist(0, 1024);
    auto                                  num_items = state.get_int64("Items");
    thrust::host_vector<int>              h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<int> d_input = h_input;
    thrust::device_vector<int> d_output(num_items);
    thrust::device_vector<int> d_count(1);
    auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        thrust::fill(d_count.begin(), d_count.end(), 0);
        timer.start();
        unstable_filter_privatization_coarsening_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        timer.stop();
    });
    state.add_global_memory_reads<int>(num_items * 2);
    state.add_global_memory_writes<int>(d_count[0]);
}
NVBENCH_BENCH(unstable_filter_privatization_coarsening_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// unstable filter kernel with cooperative groups

void stable_filter_kernel_benchmark(nvbench::state& state) {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist(0, 1024);
    auto                                  num_items = state.get_int64("Items");
    thrust::host_vector<int>              h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<int> d_input = h_input;
    thrust::device_vector<int> d_output(num_items);
    thrust::device_vector<int> d_count(1);
    auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
    thrust::device_vector<int> partial_sums(num_blocks);
    thrust::device_vector<int> flags(num_blocks, 0);
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        thrust::fill(d_count.begin(), d_count.end(), 0);
        thrust::fill(partial_sums.begin(), partial_sums.end(), 0);
        thrust::fill(flags.begin(), flags.end(), 0);
        timer.start();
        stable_filter_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), to_span(partial_sums),
            to_span(flags), pred);
        timer.stop();
    });
    state.add_global_memory_reads<int>(num_items * 2);
    state.add_global_memory_writes<int>(d_count[0]);
}
NVBENCH_BENCH(stable_filter_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// CUB Filter

void cub_filter_kernel_benchmark(nvbench::state& state) {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist(0, 1024);
    auto                                  num_items = state.get_int64("Items");
    thrust::host_vector<int>              h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<int> d_input = h_input;
    thrust::device_vector<int> d_output(num_items);
    thrust::device_vector<int> d_count(1);
    auto                       d_input_ptr        = thrust::raw_pointer_cast(d_input.data());
    auto                       d_output_ptr       = thrust::raw_pointer_cast(d_output.data());
    auto                       d_count_ptr        = thrust::raw_pointer_cast(d_count.data());
    size_t                     temp_storage_bytes = 0;
    cub::DeviceSelect::If(nullptr, temp_storage_bytes, d_input_ptr, d_output_ptr, d_count_ptr,
                          num_items, pred);
    thrust::device_vector<std::byte> d_temp_storage(temp_storage_bytes);
    auto d_temp_storage_ptr = thrust::raw_pointer_cast(d_temp_storage.data());
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        thrust::fill(d_count.begin(), d_count.end(), 0);
        timer.start();
        cub::DeviceSelect::If(d_temp_storage_ptr, temp_storage_bytes, d_input_ptr, d_output_ptr,
                              d_count_ptr, num_items, pred);
        timer.stop();
    });
    state.add_global_memory_reads<int>(num_items * 2);
    state.add_global_memory_writes<int>(d_count[0]);
}
NVBENCH_BENCH(cub_filter_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");
