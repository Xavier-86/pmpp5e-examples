// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp" // CHECK_CUDA_ERROR
#include "kernel.cuh"     // merge_kernel
#include "span_utils.hpp" // to_span

#include <algorithm>                                  // std::merge
#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/merge.h>                             // thrust::merge
#include <thrust/random.h>                            // thrust::uniform_int_distribution
#include <thrust/tabulate.h>                          // thrust::tabulate

TEST_CASE("merge correctness", "[merge][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);

    auto                       log_size         = GENERATE(range(18, 25)); // 2^18 to 2^25
    auto                       num_items        = 1u << log_size;
    auto                       output_num_items = num_items * 2;
    thrust::host_vector<float> h_A(num_items); // 2^log_size
    thrust::host_vector<float> h_B(num_items); // 2^log_size
    thrust::host_vector<float> h_C_std(output_num_items);
    thrust::host_vector<float> h_C(output_num_items);
    thrust::host_vector<float> h_C_thrust(output_num_items);
    thrust::tabulate(h_A.begin(), h_A.end(), [](auto x) { return x * 1.1f; });
    thrust::tabulate(h_B.begin(), h_B.end(), [](auto x) { return x * 1.4f; });
    thrust::device_vector<float> d_A = h_A;
    thrust::device_vector<float> d_B = h_B;
    thrust::device_vector<float> d_C_thrust(output_num_items);
    INFO("Testing: 2^" << log_size);

    merge_sequential(to_span(h_A), to_span(h_B), to_span(h_C));
    std::merge(h_A.begin(), h_A.end(), h_B.begin(), h_B.end(), h_C_std.begin());
    thrust::merge(h_A.begin(), h_A.end(), h_B.begin(), h_B.end(), h_C_thrust.begin());
    thrust::merge(d_A.begin(), d_A.end(), d_B.begin(), d_B.end(), d_C_thrust.begin());
    REQUIRE(h_C == h_C_std);
    REQUIRE(h_C_thrust == h_C_std);
    REQUIRE(d_C_thrust == h_C_std);
    //---------------------------------------------------------------------------------------------
    //  merge kernel (baseline)
    {
        thrust::device_vector<float> d_C(output_num_items);
        constexpr int                num_threads_per_block = 1024;
        auto num_blocks = cuda::ceil_div(output_num_items, num_threads_per_block);
        merge_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_A), to_span(d_B),
                                                            to_span(d_C));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_C == h_C_std);
    }
    //---------------------------------------------------------------------------------------------
    //  merge kernel with coarsening
    {
        thrust::device_vector<float> d_C(output_num_items);
        constexpr int                num_threads_per_block  = 1024;
        constexpr int                num_elements_per_block = num_threads_per_block * CoarseFactor;
        auto num_blocks = cuda::ceil_div(output_num_items, num_elements_per_block);
        merge_coarsening_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_A), to_span(d_B),
                                                                       to_span(d_C));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_C == h_C_std);
    }
    //---------------------------------------------------------------------------------------------
    //  merge kernel with tiling
    {
        thrust::device_vector<float> d_C(output_num_items);
        constexpr int                num_threads_per_block = 1024;
        auto num_blocks = cuda::ceil_div(output_num_items, num_threads_per_block);
        merge_tiling_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_A), to_span(d_B),
                                                                   to_span(d_C));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_C == h_C_std);
    }
    //---------------------------------------------------------------------------------------------
    // Merge with coarsening and register tiling
    {
        thrust::device_vector<float> d_C(output_num_items);
        constexpr int                num_threads_per_block  = 1024;
        constexpr int                num_elements_per_block = num_threads_per_block * CoarseFactor;
        auto num_blocks = cuda::ceil_div(output_num_items, num_elements_per_block);
        merge_coarsening_tiling_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_A), to_span(d_B), to_span(d_C));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_C == h_C_std);
    }
}

TEST_CASE("merge_cpu", "[merge][cpu][benchmark]") {
    auto                       num_items        = 1u << GENERATE(range(18, 25)); // 2^18 to 2^25
    auto                       output_num_items = num_items * 2;
    thrust::host_vector<float> h_A(num_items, 3.14f); // 2^log_size
    thrust::host_vector<float> h_B(num_items, 3.14f); // 2^log_size
    thrust::host_vector<float> h_C(output_num_items);
    BENCHMARK("merge_cpu | num_items: " + std::to_string(num_items)) { //
        merge_sequential(to_span(h_A), to_span(h_B), to_span(h_C));
    };
}
