// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp"    // CHECK_CUDA_ERROR
#include "kernel.cuh"        // convolution_kernel
#include "mdspan_utils.hpp"  // to_mdspan
#include "nvbench_utils.hpp" // stopping_criterion("fixed");

#include <cuda/cmath>             // cuda::ceil_div
#include <iterator>               // std::begin
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

void convolution_kernel_benchmark(nvbench::state& state) {
    float filter[FilterDim][FilterDim];
    std::fill(*std::begin(filter), *std::end(filter), 3.14f);
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(filter_cmem, filter, sizeof(filter)));
    auto                         size       = state.get_int64("Size"); // 2^7 to 2^12
    auto                         input_size = size * size;
    thrust::device_vector<float> d_input(input_size, 3.14f);
    thrust::device_vector<float> d_output(input_size);
    dim3                         num_threads_per_block(OutTileDim, OutTileDim);
    dim3                         num_blocks(cuda::ceil_div(size, num_threads_per_block.x),
                                            cuda::ceil_div(size, num_threads_per_block.y));
    state.add_global_memory_reads<float>(input_size);
    state.add_global_memory_writes<float>(input_size);
    state.exec([&](nvbench::launch&) {
        convolution_kernel<<<num_blocks, num_threads_per_block>>>(to_mdspan(d_input, size, size),
                                                                  to_mdspan(d_output, size, size));
    });
}
NVBENCH_BENCH(convolution_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 12))
    .set_stopping_criterion("fixed");
