// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp" // CHECK_CUDA_ERROR
#include "kernel.cuh"     // filter_kernel
#include "span_utils.hpp" // to_span

#include <algorithm>                                  // std::copy_if
#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution
#include <thrust/sort.h>                              // thrust::sort

struct Pred {
    __host__ __device__ bool operator()(int val) const { return val < 768; }
};

inline constexpr auto pred = Pred{};

TEST_CASE("filter correctness", "[filter][correctness]") {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist(0, 1024);

    auto                     log_size  = GENERATE(range(18, 25)); // 2^18 to 2^25
    auto                     num_items = 1u << log_size;
    thrust::host_vector<int> h_input(num_items); // 2^log_size
    thrust::host_vector<int> h_output(num_items, 0);
    thrust::host_vector<int> h_output_std(num_items);
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<int> d_input = h_input;
    INFO("Testing: 2^" << log_size);

    auto output_size     = filter_cpu(to_span(h_input), to_span(h_output), pred);
    auto it              = std::copy_if(h_input.begin(), h_input.end(), h_output_std.begin(), pred);
    auto output_size_std = std::distance(h_output_std.begin(), it);
    h_output.resize(output_size);
    h_output_std.resize(output_size_std);
    REQUIRE(h_output == h_output_std);

    thrust::host_vector<int> h_output_std_sorted = h_output_std;
    std::sort(h_output_std_sorted.begin(), h_output_std_sorted.end());
    //---------------------------------------------------------------------------------------------
    // unstable filter kernel (baseline)
    {
        thrust::device_vector<int> d_count(1, 0);
        thrust::device_vector<int> d_output(num_items);
        constexpr int              num_threads_per_block = 1024;
        auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
        unstable_filter_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_count[0] == output_size_std);
        d_output.resize(output_size_std);
        thrust::sort(d_output.begin(), d_output.end());
        REQUIRE(d_output == h_output_std_sorted);
    }
    //---------------------------------------------------------------------------------------------
    // unstable filter kernel with warp coalescing
    {
        thrust::device_vector<int> d_count(1, 0);
        thrust::device_vector<int> d_output(num_items, 0);
        constexpr int              num_threads_per_block = 1024;
        auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
        unstable_filter_warp_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_count[0] == output_size_std);
        d_output.resize(output_size_std);
        thrust::sort(d_output.begin(), d_output.end());
        REQUIRE(d_output == h_output_std_sorted);
    }
    //---------------------------------------------------------------------------------------------
    // unstable filter kernel with cooperative groups
    {
        thrust::device_vector<int> d_count(1, 0);
        thrust::device_vector<int> d_output(num_items);
        constexpr int              num_threads_per_block = 1024;
        auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
        unstable_filter_cooperative_groups_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_count[0] == output_size_std);
        d_output.resize(output_size_std);
        thrust::sort(d_output.begin(), d_output.end());
        REQUIRE(d_output == h_output_std_sorted);
    }
    //---------------------------------------------------------------------------------------------
    // unstable filter kernel with cooperative groups
    {
        thrust::device_vector<int> d_count(1, 0);
        thrust::device_vector<int> d_output(num_items);
        constexpr int              num_threads_per_block = 1024;
        auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
        unstable_filter_privatization_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_count[0] == output_size_std);
        d_output.resize(output_size_std);
        thrust::sort(d_output.begin(), d_output.end());
        REQUIRE(d_output == h_output_std_sorted);
    }
    //---------------------------------------------------------------------------------------------
    // unstable filter kernel with privatization and coarsening
    {
        thrust::device_vector<int> d_count(1, 0);
        thrust::device_vector<int> d_output(num_items);
        constexpr int              num_threads_per_block = 1024;
        auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
        unstable_filter_privatization_coarsening_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), pred);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_count[0] == output_size_std);
        d_output.resize(output_size_std);
        thrust::sort(d_output.begin(), d_output.end());
        REQUIRE(d_output == h_output_std_sorted);
    }
    //---------------------------------------------------------------------------------------------
    // stable filter kernel
    {
        thrust::device_vector<int> d_count(1, 0);
        thrust::device_vector<int> d_output(num_items);
        constexpr int              num_threads_per_block = 1024;
        auto                       num_blocks = cuda::ceil_div(num_items, num_threads_per_block);
        thrust::device_vector<int> partial_sums(num_blocks);
        thrust::device_vector<int> flags(num_blocks, 0);
        stable_filter_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(d_count), to_span(partial_sums),
            to_span(flags), pred);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_count[0] == output_size_std);
        d_output.resize(output_size_std);
        REQUIRE(d_output == h_output_std);
    }
}

TEST_CASE("filter_cpu", "[filter][cpu][benchmark]") {
    thrust::default_random_engine         rng(123456);
    thrust::uniform_int_distribution<int> dist;
    auto                                  num_items = 1u << GENERATE(range(18, 25)); // 2^18 to 2^25
    thrust::host_vector<int>              h_input(num_items);                        // 2^log_size
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::host_vector<int> h_output(num_items);
    BENCHMARK("filter_cpu | num_items: " + std::to_string(num_items)) { //
        return filter_cpu(to_span(h_input), to_span(h_output), pred);
    };
}
