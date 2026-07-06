// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // vecadd_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_span

#include <cuda/cmath>             // cuda::ceil_div
#include <cuda/functional>        // cuda::proclaim_copyable_arguments
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector
#include <thrust/transform.h>     // thrust::transform

void vecadd_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_x(num_items, 3.14f); // 2^log_size
    thrust::device_vector<float> d_y(num_items, 3.14f);
    thrust::device_vector<float> d_z(num_items);
    constexpr int                num_threads_per_block = 1024;
    auto                         num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
    state.add_global_memory_reads<float>(num_items * 2);
    state.add_global_memory_writes<float>(num_items);
    state.exec([&](nvbench::launch&) {
        vecadd_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_x), to_span(d_y),
                                                             to_span(d_z));
    });
}
NVBENCH_BENCH(vecadd_kernel_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// thrust::transform

void vecadd_thrust_device_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_x(num_items, 3.14f); // 2^log_size
    thrust::device_vector<float> d_y(num_items, 3.14f);
    thrust::device_vector<float> d_z(num_items);
    state.add_global_memory_reads<float>(num_items * 2);
    state.add_global_memory_writes<float>(num_items);
    // cuda::proclaim_copyable_arguments is an optimization hint to mark the function object as
    // permitting its arguments to be copies of whatever source they come from
    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        thrust::transform(d_x.begin(), d_x.end(), d_y.begin(), d_z.begin(),
                          cuda::proclaim_copyable_arguments(vecadd_operator{}));
    });
}
NVBENCH_BENCH(vecadd_thrust_device_benchmark)
    .add_int64_power_of_two_axis("Items", nvbench::range(18, 24))
    .set_stopping_criterion("fixed");
