// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp" // CHECK_CUDA_ERROR
#include "kernel.cuh"     // reduce_kernel
#include "span_utils.hpp" // to_span

#include <catch2/benchmark/catch_benchmark.hpp>              // BENCHMARK
#include <catch2/catch_test_macros.hpp>                      // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp>        // GENERATE
#include <catch2/matchers/catch_matchers_floating_point.hpp> // REQUIRE_THAT
#include <cuda/cmath>                                        // ceil_div
#include <numeric>                                           // std::accumulate
#include <thrust/device_vector.h>                            // thrust::device_vector
#include <thrust/generate.h>                                 // thrust::generate
#include <thrust/host_vector.h>                              // thrust::host_vector
#include <thrust/random.h>                                   // thrust::uniform_int_distribution

TEST_CASE("reduce correctness", "[reduce][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);

    auto                       log_size = GENERATE(range(18, 25)); // 2^18 to 2^25
    thrust::host_vector<float> h_input(1u << log_size);            // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<float> d_input = h_input;
    INFO("Testing: 2^" << log_size);

    auto result_cpu           = reduce_cpu(to_span(h_input));
    auto result_std           = std::accumulate(h_input.begin(), h_input.end(), 0.0f);
    auto result_std_unordered = std::reduce(h_input.begin(), h_input.end(), 0.0f);
    auto result_thrust_host   = thrust::reduce(h_input.begin(), h_input.end(), 0.0f);
    auto result_thrust_device = thrust::reduce(d_input.begin(), d_input.end(), 0.0f); // synchronous
    REQUIRE_THAT(result_cpu, Catch::Matchers::WithinRel(result_std, 0.05f));
    REQUIRE_THAT(result_std_unordered, Catch::Matchers::WithinRel(result_std, 0.05f));
    REQUIRE_THAT(result_thrust_host, Catch::Matchers::WithinRel(result_std, 0.05f));
    REQUIRE_THAT(result_thrust_device, Catch::Matchers::WithinRel(result_std, 0.05f));
    //---------------------------------------------------------------------------------------------
    // reduce kernel with atomic operations
    constexpr int num_threads_per_block = BlockDim;
    {
        thrust::device_vector<float> d_output(1, 0.0f);
        auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block);
        reduce_atomic_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                    to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE_THAT(d_output[0], Catch::Matchers::WithinRel(result_std, 0.05f));
    }
    //---------------------------------------------------------------------------------------------
    // reduce kernel with tree computation
    {
        thrust::device_vector<float> d_output(1, 0.0f);
        auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
        reduce_tree_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                  to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE_THAT(d_output[0], Catch::Matchers::WithinRel(result_std, 0.05f));
        d_input = h_input; // reset the input
    }
    //---------------------------------------------------------------------------------------------
    // reduce kernel with divergence
    {
        thrust::device_vector<float> d_output(1, 0.0f);
        auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
        reduce_divergence_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                        to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE_THAT(d_output[0], Catch::Matchers::WithinRel(result_std, 0.05f));
        d_input = h_input; // reset the input
    }
    //---------------------------------------------------------------------------------------------
    // reduce kernel with shared memory
    {
        thrust::device_vector<float> d_output(1, 0.0f);
        auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
        reduce_smem_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                  to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE_THAT(d_output[0], Catch::Matchers::WithinRel(result_std, 0.05f));
    }
    //---------------------------------------------------------------------------------------------
    // reduce kernel with warp shuffle
    {
        thrust::device_vector<float> d_output(1, 0.0f);
        auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
        reduce_warp_shuffle_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                          to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE_THAT(d_output[0], Catch::Matchers::WithinRel(result_std, 0.05f));
    }
    //---------------------------------------------------------------------------------------------
    // reduce kernel two-stage with warp shuffle
    {
        thrust::device_vector<float> d_output(1, 0.0f);
        auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2);
        reduce_two_stage_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                       to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE_THAT(d_output[0], Catch::Matchers::WithinRel(result_std, 0.05f));
    }
    //---------------------------------------------------------------------------------------------
    // reduce kernel two-stage with coarsening
    {
        thrust::device_vector<float> d_output(1, 0.0f);
        auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2 * CoarseFactor);
        reduce_coarse_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                    to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE_THAT(d_output[0], Catch::Matchers::WithinRel(result_std, 0.05f));
    }
    //---------------------------------------------------------------------------------------------
    // reduce kernel one-stage with coarsening and warp shuffle
    {
        thrust::device_vector<float> d_output(1, 0.0f);
        auto num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block * 2 * CoarseFactor);
        reduce_one_stage_smem_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_input),
                                                                            to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE_THAT(d_output[0], Catch::Matchers::WithinRel(result_std, 0.05f));
    }
}

TEST_CASE("reduce_cpu", "[reduce][cpu][benchmark]") {
    auto                       num_items = 1u << GENERATE(range(18, 25)); // 2^18 to 2^25
    thrust::host_vector<float> h_input(num_items, 3.14f);

    BENCHMARK("reduce_cpu | num_items: " + std::to_string(num_items)) { //
        return reduce_cpu(to_span(h_input));
    };
}
