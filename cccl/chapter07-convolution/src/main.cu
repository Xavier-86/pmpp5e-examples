// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp" // check_result
#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "kernel.cuh"       // convolution_kernel
#include "mdspan_utils.hpp" // to_mdspan

#include <algorithm>                                  // std::fill
#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <iterator>                                   // std::begin
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("convolution correctness", "[convolution][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 100);

    float                      filter[FilterDim][FilterDim];
    auto                       height     = GENERATE(2048, 4096);
    auto                       width      = GENERATE(2048, 4096);
    auto                       input_size = height * width;
    thrust::host_vector<float> h_input(input_size);
    thrust::host_vector<float> h_output(input_size);
    thrust::generate(*std::begin(filter), *std::end(filter), [&] { return dist(rng); });
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    convolution_cpu(to_mdspan(filter), to_mdspan(h_input, height, width),
                    to_mdspan(h_output, height, width));
    //---------------------------------------------------------------------------------------------
    // GPU convolution
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(filter_cmem, filter, sizeof(filter)));
    thrust::device_vector<float> d_input = h_input;
    thrust::device_vector<float> d_output(input_size);
    dim3                         num_threads_per_block(OutTileDim, OutTileDim);
    dim3                         num_blocks(cuda::ceil_div(width, num_threads_per_block.x),
                                            cuda::ceil_div(height, num_threads_per_block.y));
    convolution_kernel<<<num_blocks, num_threads_per_block>>>(to_mdspan(d_input, height, width),
                                                              to_mdspan(d_output, height, width));
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
    check_results(d_output, h_output);
}

TEST_CASE("convolution_cpu", "[convolution][cpu][benchmark]") {
    float filter[FilterDim][FilterDim];
    auto  filter_ptr = &filter[0][0];
    std::fill(filter_ptr, filter_ptr + FilterDim * FilterDim, 3.14f);
    auto                       size       = 1u << GENERATE(range(7, 12)); // 2^7 to 2^12
    auto                       input_size = size * size;
    thrust::host_vector<float> h_input(input_size, 3.14f);
    thrust::host_vector<float> h_output(input_size);
    BENCHMARK("convolution_cpu | size: " + std::to_string(size) + "x" + std::to_string(size)) { //
        convolution_cpu(to_mdspan(filter), to_mdspan(h_input, size, size),
                        to_mdspan(h_output, size, size));
    };
}
