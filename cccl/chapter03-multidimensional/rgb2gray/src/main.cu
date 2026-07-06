// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp" // CHECK_CUDA_ERROR
#include "kernel.cuh"     // rgb2gray_kernel
#include "span_utils.hpp" // to_span

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("rgb2gray correctness", "[rgb2gray][correctness]") {
    thrust::default_random_engine             rng(123456);
    thrust::uniform_int_distribution<pixel_t> dist;

    auto                         height     = GENERATE(512, 1024);
    auto                         width      = GENERATE(512, 1024);
    auto                         image_size = height * width;
    thrust::host_vector<pixel_t> h_red(image_size);
    thrust::host_vector<pixel_t> h_green(image_size);
    thrust::host_vector<pixel_t> h_blue(image_size);
    thrust::host_vector<pixel_t> h_gray(image_size);
    thrust::generate(h_red.begin(), h_red.end(), [&] { return dist(rng); });
    thrust::generate(h_green.begin(), h_green.end(), [&] { return dist(rng); });
    thrust::generate(h_blue.begin(), h_blue.end(), [&] { return dist(rng); });
    rgb2gray_cpu(to_mdspan(h_red, height, width), to_mdspan(h_green, height, width),
                 to_mdspan(h_blue, height, width), to_mdspan(h_gray, height, width));

    thrust::device_vector<pixel_t> d_red   = h_red;
    thrust::device_vector<pixel_t> d_green = h_green;
    thrust::device_vector<pixel_t> d_blue  = h_blue;
    thrust::device_vector<pixel_t> d_gray(image_size);
    dim3                           num_threads_per_block(16, 16);
    dim3                           num_blocks(cuda::ceil_div(width, num_threads_per_block.x),
                                              cuda::ceil_div(height, num_threads_per_block.y));
    rgb2gray_kernel<<<num_blocks, num_threads_per_block>>>(
        to_mdspan(d_red, height, width), to_mdspan(d_green, height, width),
        to_mdspan(d_blue, height, width), to_mdspan(d_gray, height, width));
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());

    REQUIRE(d_gray == h_gray);
}

TEST_CASE("rgb2gray_cpu", "[rgb2gray][cpu][benchmark]") {
    auto                         size       = 1u << GENERATE(range(7, 10)); // 2^7 to 2^10
    auto                         image_size = size * size;
    thrust::host_vector<pixel_t> h_red(image_size, 123);
    thrust::host_vector<pixel_t> h_green(image_size, 123);
    thrust::host_vector<pixel_t> h_blue(image_size, 123);
    thrust::host_vector<pixel_t> h_gray(image_size);
    BENCHMARK("rgb2gray_cpu | Size: " + std::to_string(size) + "x" + std::to_string(size)) { //
        rgb2gray_cpu(to_mdspan(h_red, size, size), to_mdspan(h_green, size, size),
                     to_mdspan(h_blue, size, size), to_mdspan(h_gray, size, size));
    };
}
