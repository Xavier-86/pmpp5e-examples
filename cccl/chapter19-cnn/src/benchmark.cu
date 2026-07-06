// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // convolution_kernel
#include "mdspan_utils.hpp"  // to_mdspan
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "problem_size.hpp"  // FilterSize

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

//-------------------------------------------------------------------------------------------------
// convolutional layer kernel

void convolutional_layer_kernel_benchmark(nvbench::state& state) {
    using cuda::std::tuple;
    auto                         size             = state.get_int64("Size");
    auto                         input_map_height = size;                             // H_in
    auto                         input_map_width  = size;                             // W_in
    auto                         input_map_size = input_map_height * input_map_width; // H_in * W_in
    auto                         output_map_height = input_map_height - FilterSize + 1;
    auto                         output_map_width  = input_map_width - FilterSize + 1;
    auto                         output_map_size   = output_map_height * output_map_width;
    auto                         input_size        = BatchSize * Channels * input_map_size;
    auto                         output_size       = BatchSize * NumOutputMaps * output_map_size;
    auto                         weight_size       = NumOutputMaps * Channels * Filter2DSize;
    thrust::device_vector<float> d_input_map_buffer(input_size, 3.14f);
    thrust::device_vector<float> d_weights_buffer(weight_size, 3.14f);
    thrust::device_vector<float> d_output_map_buffer(output_size);
    auto d_input_map = to_mdspan(d_input_map_buffer, BatchSize, Channels, input_map_height,
                                 input_map_width);
    auto d_weights   = to_mdspan(d_weights_buffer, NumOutputMaps, Channels, FilterSize, FilterSize);
    auto d_output_map = to_mdspan(d_output_map_buffer, BatchSize, NumOutputMaps, output_map_height,
                                  output_map_width);
    state.add_global_memory_reads<float>(d_input_map.size() + d_weights.size());
    state.add_global_memory_writes<float>(d_output_map.size());

    state.exec([&](nvbench::launch&) {
        cub::DeviceFor::ForEachInExtents(
            d_output_map.extents(), [=] __device__(int, int n, int m, int h, int w) {
                using cuda::std::submdspan;
                tuple h_to_end{h, d_input_map.extent(2)};
                tuple w_to_end{w, d_input_map.extent(3)};
                auto  input_map_sub      = submdspan(d_input_map, n, Full, h_to_end, w_to_end);
                auto  weights_sub        = submdspan(d_weights, m, Full, Full, Full);
                d_output_map(n, m, h, w) = convolutional_layer_filter(input_map_sub, weights_sub);
            });
    });
}
NVBENCH_BENCH(convolutional_layer_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 9))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Convolutional layer GEMM kernel

void convolutional_layer_gemm_kernel_benchmark(nvbench::state& state) {
    using cuda::std::tuple;
    auto                         size             = state.get_int64("Size");
    auto                         input_map_height = size;                             // H_in
    auto                         input_map_width  = size;                             // W_in
    auto                         input_map_size = input_map_height * input_map_width; // H_in * W_in
    auto                         output_map_height = input_map_height - FilterSize + 1;
    auto                         output_map_width  = input_map_width - FilterSize + 1;
    auto                         output_map_size   = output_map_height * output_map_width;
    auto                         input_size        = BatchSize * Channels * input_map_size;
    auto                         output_size       = BatchSize * NumOutputMaps * output_map_size;
    auto                         weight_size       = NumOutputMaps * Channels * Filter2DSize;
    thrust::device_vector<float> d_input_map_buffer(input_size, 3.14f);
    thrust::device_vector<float> d_weights_buffer(weight_size, 3.14f);
    thrust::device_vector<float> d_output_map_buffer(output_size);
    auto d_input_map = to_mdspan(d_input_map_buffer, BatchSize, Channels, input_map_height,
                                 input_map_width);
    auto d_weights = to_mdspan(d_weights_buffer, NumOutputMaps, Channels * FilterSize * FilterSize);
    auto d_output_map = to_mdspan(d_output_map_buffer, BatchSize, NumOutputMaps,
                                  output_map_height * output_map_width);
    auto grid_y       = cuda::ceil_div(d_output_map.extent(1), TileWidth);
    int  grid_x       = cuda::ceil_div(d_output_map.extent(2), TileWidth);
    dim3 block_dim(TileWidth, TileWidth);
    dim3 grid_dim(grid_x, grid_y, BatchSize);
    state.add_global_memory_reads<float>(d_input_map.size() + d_weights.size());
    state.add_global_memory_writes<float>(d_output_map.size());

    state.exec([&](nvbench::launch&) {
        convolutional_layer_gemm_kernel<<<grid_dim, block_dim>>>(d_input_map, d_weights, FilterSize,
                                                                 output_map_width, d_output_map);
    });
}
NVBENCH_BENCH(convolutional_layer_gemm_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(7, 9))
    .set_stopping_criterion("fixed");
