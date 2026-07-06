// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // merge_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_span

#include <cub/device/device_merge.cuh> // cub::DeviceMerge
#include <cuda/cmath>                  // cuda::ceil_div
#include <nvbench/exec_tag.cuh>        // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>         // nvbench
#include <thrust/device_vector.h>      // thrust::device_vector
#include <thrust/merge.h>              // thrust::merge

inline constexpr int num_threads_per_block = 1024;

//-------------------------------------------------------------------------------------------------
// merge kernel (baseline)

void merge_kernel_benchmark(nvbench::state& state) {
    auto                         num_items        = state.get_int64("Items");
    auto                         output_num_items = num_items * 2;
    thrust::device_vector<float> d_A(num_items); // 2^log_size
    thrust::device_vector<float> d_B(num_items); // 2^log_size
    thrust::device_vector<float> d_C(output_num_items);
    auto num_blocks = cuda::ceil_div(output_num_items, num_threads_per_block);
    state.add_global_memory_reads<float>(num_items * 2);
    state.add_global_memory_writes<float>(num_items * 2);
    state.exec([&](nvbench::launch&) {
        merge_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_A), to_span(d_B),
                                                            to_span(d_C));
    });
}
NVBENCH_BENCH(merge_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// merge kernel with coarsening

void merge_coarsening_kernel_benchmark(nvbench::state& state) {
    auto                         num_items        = state.get_int64("Items");
    auto                         output_num_items = num_items * 2;
    thrust::device_vector<float> d_A(num_items); // 2^log_size
    thrust::device_vector<float> d_B(num_items); // 2^log_size
    thrust::device_vector<float> d_C(output_num_items);
    constexpr int                num_elements_per_block = num_threads_per_block * CoarseFactor;
    auto num_blocks = cuda::ceil_div(output_num_items, num_elements_per_block);
    state.add_global_memory_reads<float>(num_items * 2);
    state.add_global_memory_writes<float>(num_items * 2);
    state.exec([&](nvbench::launch&) {
        merge_coarsening_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_A), to_span(d_B),
                                                                       to_span(d_C));
    });
}
NVBENCH_BENCH(merge_coarsening_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// merge kernel with tiling

void merge_tiling_kernel_benchmark(nvbench::state& state) {
    auto                         num_items        = state.get_int64("Items");
    auto                         output_num_items = num_items * 2;
    thrust::device_vector<float> d_A(num_items); // 2^log_size
    thrust::device_vector<float> d_B(num_items); // 2^log_size
    thrust::device_vector<float> d_C(output_num_items);
    auto num_blocks = cuda::ceil_div(output_num_items, num_threads_per_block);
    state.add_global_memory_reads<float>(num_items * 2);
    state.add_global_memory_writes<float>(num_items * 2);
    state.exec([&](nvbench::launch&) {
        merge_tiling_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_A), to_span(d_B),
                                                                   to_span(d_C));
    });
}
NVBENCH_BENCH(merge_tiling_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// merge kernel with coarsening and register tiling

void merge_coarsening_tiling_kernel_benchmark(nvbench::state& state) {
    auto                         num_items        = state.get_int64("Items");
    auto                         output_num_items = num_items * 2;
    thrust::device_vector<float> d_A(num_items); // 2^log_size
    thrust::device_vector<float> d_B(num_items); // 2^log_size
    thrust::device_vector<float> d_C(output_num_items);
    constexpr int                num_elements_per_block = num_threads_per_block * CoarseFactor;
    auto num_blocks = cuda::ceil_div(output_num_items, num_elements_per_block);
    state.add_global_memory_reads<float>(num_items * 2);
    state.add_global_memory_writes<float>(num_items * 2);
    state.exec([&](nvbench::launch&) {
        merge_coarsening_tiling_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_A), to_span(d_B), to_span(d_C));
    });
}
NVBENCH_BENCH(merge_coarsening_tiling_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// thrust::merge

void thrust_merge_kernel_benchmark(nvbench::state& state) {
    auto                         num_items        = state.get_int64("Items");
    auto                         output_num_items = num_items * 2;
    thrust::device_vector<float> d_A(num_items); // 2^log_size
    thrust::device_vector<float> d_B(num_items); // 2^log_size
    thrust::device_vector<float> d_C(output_num_items);
    state.add_global_memory_reads<float>(num_items * 2);
    state.add_global_memory_writes<float>(num_items * 2);
    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        thrust::merge(d_A.begin(), d_A.end(), d_B.begin(), d_B.end(), d_C.begin());
    });
}
NVBENCH_BENCH(thrust_merge_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// CUB Merge

void cub_merge_kernel_benchmark(nvbench::state& state) {
    auto                         num_items        = state.get_int64("Items");
    auto                         output_num_items = num_items * 2;
    thrust::device_vector<float> d_A(num_items); // 2^log_size
    thrust::device_vector<float> d_B(num_items); // 2^log_size
    thrust::device_vector<float> d_C(output_num_items);
    auto                         d_A_ptr            = thrust::raw_pointer_cast(d_A.data());
    auto                         d_B_ptr            = thrust::raw_pointer_cast(d_B.data());
    auto                         d_C_ptr            = thrust::raw_pointer_cast(d_C.data());
    size_t                       temp_storage_bytes = 0;
    cub::DeviceMerge::MergeKeys(nullptr, temp_storage_bytes, d_A_ptr, d_A.size(), d_B_ptr,
                                d_B.size(), d_C_ptr);
    thrust::device_vector<std::byte> d_temp_storage(temp_storage_bytes);
    auto d_temp_storage_ptr = thrust::raw_pointer_cast(d_temp_storage.data());
    state.add_global_memory_reads<float>(num_items * 2);
    state.add_global_memory_writes<float>(num_items * 2);
    state.exec([&](nvbench::launch&) {
        cub::DeviceMerge::MergeKeys(d_temp_storage_ptr, temp_storage_bytes, d_A_ptr, d_A.size(),
                                    d_B_ptr, d_B.size(), d_C_ptr);
    });
}
NVBENCH_BENCH(cub_merge_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");
