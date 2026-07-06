// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // sort_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_span

#include <cub/device/device_radix_sort.cuh> // cub::DeviceRadixSort
#include <cuda/cmath>                       // cuda::ceil_div
#include <nvbench/exec_tag.cuh>             // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>              // nvbench
#include <thrust/device_vector.h>           // thrust::device_vector
#include <thrust/generate.h>                // thrust::generate
#include <thrust/random.h>                  // thrust::uniform_int_distribution
#include <thrust/sort.h>                    // thrust::sort

//-------------------------------------------------------------------------------------------------
// sort kernel

void sort_kernel_benchmark(nvbench::state& state) {
    auto                                     num_items = state.get_int64("Items");
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);
    thrust::host_vector<float>               h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });

    thrust::device_vector<float> d_input                = h_input;
    constexpr int                num_threads_per_block  = 1024;
    auto                         num_elements_per_block = num_threads_per_block * 2;
    auto                         num_blocks     = cuda::ceil_div(num_items, num_elements_per_block);
    int                          num_iterations = 0;
    auto                         timer_tag = nvbench::exec_tag::timer | nvbench::exec_tag::sync;
    state.exec(timer_tag, [&](nvbench::launch&, auto& timer) {
        timer.start();
        thrust::device_vector<bool> d_has_changed(1);
        do {
            thrust::fill(d_has_changed.begin(), d_has_changed.end(), false);
            sort_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                               to_span(d_has_changed), 0);
            sort_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                               to_span(d_has_changed), 1);
            num_iterations++;
        } while (d_has_changed[0]);
        timer.stop();
        d_input = h_input;
    });
    state.add_global_memory_reads<float>(num_items * num_iterations);
    state.add_global_memory_writes<float>(num_items);
}
NVBENCH_BENCH(sort_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 21))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// thrust::sort

void thrust_sort_kernel_benchmark(nvbench::state& state) {
    auto                                     num_items = state.get_int64("Items");
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);
    thrust::host_vector<float>               h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<float> d_input = h_input;
    state.add_global_memory_reads<float>(num_items);
    state.add_global_memory_writes<float>(num_items);
    auto timer_tag = nvbench::exec_tag::timer | nvbench::exec_tag::sync;
    state.exec(timer_tag, [&](nvbench::launch&, auto& timer) {
        timer.start();
        thrust::sort(d_input.begin(), d_input.end());
        timer.stop();
        d_input = h_input;
    });
}
NVBENCH_BENCH(thrust_sort_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// CUB Reduction

void cub_sort_kernel_benchmark(nvbench::state& state) {
    auto                                     num_items = state.get_int64("Items");
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);
    thrust::host_vector<float>               h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<float> d_input            = h_input;
    auto                         d_input_ptr        = thrust::raw_pointer_cast(d_input.data());
    size_t                       temp_storage_bytes = 0;
    cub::DeviceRadixSort::SortKeys(nullptr, temp_storage_bytes, d_input_ptr, d_input_ptr,
                                   d_input.size());
    thrust::device_vector<std::byte> d_temp_storage(temp_storage_bytes);
    auto d_temp_storage_ptr = thrust::raw_pointer_cast(d_temp_storage.data());
    state.add_global_memory_reads<float>(num_items);
    state.add_global_memory_writes<float>(num_items);
    auto timer_tag = nvbench::exec_tag::timer | nvbench::exec_tag::sync;
    state.exec(timer_tag, [&](nvbench::launch&, auto& timer) {
        timer.start();
        cub::DeviceRadixSort::SortKeys(d_temp_storage_ptr, temp_storage_bytes, d_input_ptr,
                                       d_input_ptr, d_input.size());
        timer.stop();
        d_input = h_input;
    });
}
NVBENCH_BENCH(cub_sort_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");
