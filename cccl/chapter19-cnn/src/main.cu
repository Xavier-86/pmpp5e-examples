// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp" // check_result
#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "kernel.cuh"       // convolution_kernel
#include "mdspan_utils.hpp" // to_mdspan
#include "problem_size.hpp" // FilterSize

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/execution_policy.h>                  // thrust::host
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("convolution correctness", "[convolution][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 100);

    auto                       input_map_height = GENERATE(128, 256);                 // H_in
    auto                       input_map_width  = GENERATE(128, 256);                 // W_in
    auto                       input_map_size   = input_map_height * input_map_width; // H_in * W_in
    auto                       output_map_height = input_map_height - FilterSize + 1;
    auto                       output_map_width  = input_map_width - FilterSize + 1;
    auto                       output_map_size   = output_map_height * output_map_width;
    auto                       input_size        = BatchSize * Channels * input_map_size;
    auto                       output_size       = BatchSize * NumOutputMaps * output_map_size;
    auto                       weight_size       = NumOutputMaps * Channels * Filter2DSize;
    thrust::host_vector<float> h_input_map_buffer(input_size);
    thrust::host_vector<float> h_weights_buffer(weight_size);
    thrust::host_vector<float> h_output_map_buffer(output_size);
    thrust::generate(h_input_map_buffer.begin(), h_input_map_buffer.end(),
                     [&] { return dist(rng); });
    thrust::generate(h_weights_buffer.begin(), h_weights_buffer.end(), [&] { return dist(rng); });

    auto h_input_map = to_mdspan(h_input_map_buffer, BatchSize, Channels, input_map_height,
                                 input_map_width);
    auto h_weights   = to_mdspan(h_weights_buffer, NumOutputMaps, Channels, FilterSize, FilterSize);
    auto h_output_map = to_mdspan(h_output_map_buffer, BatchSize, NumOutputMaps, output_map_height,
                                  output_map_width);
    convolutional_layer_cpu(h_input_map, h_weights, h_output_map);

    thrust::device_vector<float> d_input_map_buffer = h_input_map_buffer;
    thrust::device_vector<float> d_weights_buffer   = h_weights_buffer;
    //---------------------------------------------------------------------------------------------
    // convolutional layer kernel
    {
        using cuda::std::tuple;
        thrust::device_vector<float> d_output_map_buffer(output_size);
        auto d_input_map  = to_mdspan(d_input_map_buffer, BatchSize, Channels, input_map_height,
                                      input_map_width);
        auto d_weights    = to_mdspan(d_weights_buffer, NumOutputMaps, Channels, FilterSize,
                                      FilterSize);
        auto d_output_map = to_mdspan(d_output_map_buffer, BatchSize, NumOutputMaps,
                                      output_map_height, output_map_width);
        cub::DeviceFor::ForEachInExtents(
            d_output_map.extents(), [=] __device__(int, int n, int m, int h, int w) {
                using cuda::std::submdspan;
                tuple h_to_end{h, d_input_map.extent(2)};
                tuple w_to_end{w, d_input_map.extent(3)};
                auto  input_map_sub      = submdspan(d_input_map, n, Full, h_to_end, w_to_end);
                auto  weights_sub        = submdspan(d_weights, m, Full, Full, Full);
                d_output_map(n, m, h, w) = convolutional_layer_filter(input_map_sub, weights_sub);
            });
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output_map_buffer, h_output_map_buffer);
    }
    //---------------------------------------------------------------------------------------------
    // Convolutional layer GEMM kernel
    {
        thrust::device_vector<float> d_output_map_buffer(output_size);
        auto d_input_map = to_mdspan(d_input_map_buffer, BatchSize, Channels, input_map_height,
                                     input_map_width);
        // linearize the last three dimensions
        auto d_weights = to_mdspan(d_weights_buffer, NumOutputMaps,
                                   Channels * FilterSize * FilterSize);
        // linearize the last two dimensions
        auto d_output_map = to_mdspan(d_output_map_buffer, BatchSize, NumOutputMaps,
                                      output_map_height * output_map_width);
        // number of tiles in the horizontal dimension of all output feature maps
        auto grid_y = cuda::ceil_div(d_output_map.extent(1), TileWidth);
        // number of tiles in the vertical dimension of all output feature maps
        int  grid_x = cuda::ceil_div(d_output_map.extent(2), TileWidth);
        dim3 block_dim(TileWidth, TileWidth);
        dim3 grid_dim(grid_x, grid_y, BatchSize);
        convolutional_layer_gemm_kernel<<<grid_dim, block_dim>>>(d_input_map, d_weights, FilterSize,
                                                                 output_map_width, d_output_map);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output_map_buffer, h_output_map_buffer);
    }
}

TEST_CASE("convolutional_layer_cpu", "[convolutional_layer_cpu][cpu][benchmark]") {
    auto                       size             = 1u << GENERATE(range(7, 8));        //
    auto                       input_map_height = size;                               // H_in
    auto                       input_map_width  = size;                               // W_in
    auto                       input_map_size   = input_map_height * input_map_width; // H_in * W_in
    auto                       output_map_height = input_map_height - FilterSize + 1;
    auto                       output_map_width  = input_map_width - FilterSize + 1;
    auto                       output_map_size   = output_map_height * output_map_width;
    auto                       input_size        = BatchSize * Channels * input_map_size;
    auto                       output_size       = BatchSize * NumOutputMaps * output_map_size;
    auto                       weight_size       = NumOutputMaps * Channels * Filter2DSize;
    thrust::host_vector<float> h_input_map_buffer(input_size, 3.14f);
    thrust::host_vector<float> h_weights_buffer(weight_size, 3.14f);
    thrust::host_vector<float> h_output_map_buffer(output_size);
    auto h_input_map = to_mdspan(h_input_map_buffer, BatchSize, Channels, input_map_height,
                                 input_map_width);
    auto h_weights   = to_mdspan(h_weights_buffer, NumOutputMaps, Channels, FilterSize, FilterSize);
    auto h_output_map = to_mdspan(h_output_map_buffer, BatchSize, NumOutputMaps, output_map_height,
                                  output_map_width);
    BENCHMARK("convolutional_layer_cpu | size: " + std::to_string(input_map_height) + "x" +
              std::to_string(input_map_width)) {
        convolutional_layer_cpu(h_input_map, h_weights, h_output_map);
    };
}
