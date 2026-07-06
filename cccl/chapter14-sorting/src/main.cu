// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp" // CHECK_CUDA_ERROR
#include "kernel.cuh"     // sort_kernel
#include "span_utils.hpp" // to_span

#include <algorithm>                                  // std::sort
#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution
#include <thrust/sort.h>                              // thrust::sort

TEST_CASE("sort correctness", "[sort][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);

    auto                       log_size  = GENERATE(range(16, 19)); // 2^16 to 2^19
    auto                       num_items = 1u << log_size;
    thrust::host_vector<float> h_input(num_items); // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::host_vector<float>   h_output        = h_input;
    thrust::host_vector<float>   h_output_std    = h_input;
    thrust::host_vector<float>   h_output_thrust = h_input;
    thrust::device_vector<float> d_output_thrust = h_input;
    INFO("Testing: 2^" << log_size);

    sort_cpu(to_span(h_output));
    std::sort(h_output_std.begin(), h_output_std.end());
    thrust::sort(h_output_thrust.begin(), h_output_thrust.end());
    thrust::sort(d_output_thrust.begin(), d_output_thrust.end());
    REQUIRE(h_output == h_output_std);
    REQUIRE(h_output_thrust == h_output_std);
    REQUIRE(d_output_thrust == h_output_std);
    //---------------------------------------------------------------------------------------------
    // Sort
    thrust::device_vector<float> d_output = h_input;
    thrust::device_vector<bool>  d_has_changed(1);
    constexpr int                num_threads_per_block  = 1024;
    constexpr int                num_elements_per_block = 2 * num_threads_per_block;
    auto                         num_blocks = cuda::ceil_div(num_items, num_elements_per_block);
    do {
        thrust::fill(d_has_changed.begin(), d_has_changed.end(), false);
        sort_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_output),
                                                           to_span(d_has_changed), 0);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        sort_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_output),
                                                           to_span(d_has_changed), 1);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
    } while (d_has_changed[0]);
    REQUIRE(d_output == h_output_std);
}

TEST_CASE("sort_cpu", "[sort][cpu][benchmark]") {
    auto                          num_items = 1u << GENERATE(range(18, 25)); // 2^18 to 2^25
    thrust::host_vector<float>    h_input_orig(num_items);
    thrust::default_random_engine rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);
    thrust::generate(h_input_orig.begin(), h_input_orig.end(), [&] { return dist(rng); });
    thrust::host_vector<float> h_input = h_input_orig;

    BENCHMARK_ADVANCED("sort_cpu | N=" +
                       std::to_string(num_items))(Catch::Benchmark::Chronometer meter) { //
        meter.measure([&] { sort_cpu(to_span(h_input)); });
        h_input = h_input_orig;
    };
}
