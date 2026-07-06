// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // histogram_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_span

#include <cub/cub.cuh>            // cub::DeviceHistogram
#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

//-------------------------------------------------------------------------------------------------
// Histogram Kernel (no shared memory)

void histogram_kernel_benchmark(nvbench::state& state) {
    auto                            height     = state.get_int64("Size");
    auto                            width      = state.get_int64("Size");
    auto                            image_size = height * width;
    thrust::device_vector<pixel_t>  d_image(image_size, 123);
    thrust::device_vector<unsigned> d_bins(NumBins, 0);
    int                             num_threads_per_block = 1024;
    int                             num_blocks = cuda::ceil_div(image_size, num_threads_per_block);
    state.add_global_memory_reads<pixel_t>(image_size);
    state.add_global_memory_writes<unsigned>(NumBins);
    state.exec([&](nvbench::launch&) {
        histogram_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_image), to_span(d_bins));
    });
}
NVBENCH_BENCH(histogram_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(10, 14))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Histogram Kernel with shared memory

void histogram_kernel_smem_benchmark(nvbench::state& state) {
    auto                            height     = state.get_int64("Size");
    auto                            width      = state.get_int64("Size");
    auto                            image_size = height * width;
    thrust::device_vector<pixel_t>  d_image(image_size, 123);
    thrust::device_vector<unsigned> d_bins(NumBins, 0);
    int                             num_threads_per_block = 1024;
    int                             num_blocks = cuda::ceil_div(image_size, num_threads_per_block);
    state.add_global_memory_reads<pixel_t>(image_size);
    state.add_global_memory_writes<unsigned>(NumBins);
    state.exec([&](nvbench::launch&) {
        histogram_smem_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_image),
                                                                     to_span(d_bins));
    });
}
NVBENCH_BENCH(histogram_kernel_smem_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(10, 14))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Histogram Kernel with shared memory and coarsening

void histogram_kernel_coarse_benchmark(nvbench::state& state) {
    auto                            height     = state.get_int64("Size");
    auto                            width      = state.get_int64("Size");
    auto                            image_size = height * width;
    thrust::device_vector<pixel_t>  d_image(image_size, 123);
    thrust::device_vector<unsigned> d_bins(NumBins, 0);
    int                             num_threads_per_block = 1024;
    int                             elements_per_block    = CoarseFactor * num_threads_per_block;
    int                             num_blocks = cuda::ceil_div(image_size, elements_per_block);
    state.add_global_memory_reads<pixel_t>(image_size);
    state.add_global_memory_writes<unsigned>(NumBins);
    state.exec([&](nvbench::launch&) {
        histogram_coarse_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_image),
                                                                       to_span(d_bins));
    });
}
NVBENCH_BENCH(histogram_kernel_coarse_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(10, 14))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// CUB Histogram

void histogram_cub_benchmark(nvbench::state& state) {
    auto                            height     = state.get_int64("Size");
    auto                            width      = state.get_int64("Size");
    auto                            image_size = height * width;
    thrust::device_vector<pixel_t>  d_image(image_size, 123);
    thrust::device_vector<unsigned> d_bins(NumBins, 0);
    auto                            d_image_ptr        = thrust::raw_pointer_cast(d_image.data());
    auto                            d_bins_ptr         = thrust::raw_pointer_cast(d_bins.data());
    size_t                          temp_storage_bytes = 0;
    cub::DeviceHistogram::HistogramEven(nullptr, temp_storage_bytes, d_image_ptr, d_bins_ptr,
                                        NumBins + 1, 0, NumBins, image_size);
    thrust::device_vector<std::byte> d_temp_storage(temp_storage_bytes);
    auto d_temp_storage_ptr = thrust::raw_pointer_cast(d_temp_storage.data());
    state.add_global_memory_reads<pixel_t>(image_size);
    state.add_global_memory_writes<unsigned>(NumBins);
    state.exec([&](nvbench::launch&) {
        cub::DeviceHistogram::HistogramEven(d_temp_storage_ptr, temp_storage_bytes, d_image_ptr,
                                            d_bins_ptr, NumBins + 1, 0, NumBins, image_size);
    });
}
NVBENCH_BENCH(histogram_cub_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(10, 14))
    .set_stopping_criterion("fixed");
