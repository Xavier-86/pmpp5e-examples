// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "kernel.cuh"       // blur_kernel
#include "mdspan_utils.hpp" // to_mdspan

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("blur correctness", "[blur][correctness]") {
    thrust::default_random_engine             rng(123456);
    thrust::uniform_int_distribution<pixel_t> dist;

    auto                         height     = GENERATE(512, 1024);
    auto                         width      = GENERATE(512, 1024);
    auto                         image_size = height * width;
    thrust::host_vector<pixel_t> h_image(image_size);
    thrust::host_vector<pixel_t> h_blurred(image_size);
    thrust::generate(h_image.begin(), h_image.end(), [&] { return dist(rng); });
    blur_cpu(to_mdspan(h_image, height, width), to_mdspan(h_blurred, height, width));

    thrust::device_vector<pixel_t> d_image = h_image;
    thrust::device_vector<pixel_t> d_blurred(image_size);
    dim3                           num_threads_per_block(16, 16);
    dim3                           num_blocks(cuda::ceil_div(width, num_threads_per_block.x),
                                              cuda::ceil_div(height, num_threads_per_block.y));
    blur_kernel<<<num_blocks, num_threads_per_block>>>(to_mdspan(d_image, height, width),
                                                       to_mdspan(d_blurred, height, width));
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
    REQUIRE(d_blurred == h_blurred);
}

TEST_CASE("blur_cpu", "[blur][cpu][benchmark]") {
    auto                         size       = 1u << GENERATE(range(7, 10)); // 2^7 to 2^10
    auto                         image_size = size * size;
    thrust::host_vector<pixel_t> h_image(image_size, 123);
    thrust::host_vector<pixel_t> h_blurred(image_size, 123);
    BENCHMARK("blur_cpu | size: " + std::to_string(size) + "x" + std::to_string(size)) { //
        blur_cpu(to_mdspan(h_image, size, size), to_mdspan(h_blurred, size, size));
    };
}
