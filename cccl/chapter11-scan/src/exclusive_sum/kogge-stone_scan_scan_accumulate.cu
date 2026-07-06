// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp"
#include "host_utils.hpp"                              // CHECK_CUDA_ERROR
#include "kogge-stone_scan_scan_accumulate_kernel.cuh" // scan_baseline_kernel
#include "scan_common.cuh"                             // float
#include "span_utils.hpp"                              // to_span

#include <catch2/benchmark/catch_benchmark.hpp>              // BENCHMARK
#include <catch2/catch_test_macros.hpp>                      // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp>        // GENERATE
#include <catch2/matchers/catch_matchers_floating_point.hpp> // REQUIRE_THAT
#include <cuda/cmath>                                        // ceil_div
#include <numeric>                                           // std::exclusive_scan
#include <thrust/device_vector.h>                            // thrust::device_vector
#include <thrust/generate.h>                                 // thrust::generate
#include <thrust/host_vector.h>                              // thrust::host_vector
#include <thrust/random.h>                                   // thrust::uniform_int_distribution
#include <thrust/scan.h>                                     // thrust::exclusive_scan

namespace exclusive_scan::kogge_stone::scan_scan_accumulate {

TEST_CASE("exclusive_scan (scan_scan_accumulate) correctness",
          "[exclusive_scan][kogge_stone][scan_scan_accumulate][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 1);

    auto                       log_size  = GENERATE(range(18, 21)); // 2^18 to 2^21
    auto                       num_items = 1u << log_size;          // 2^log_size
    thrust::host_vector<float> h_input(num_items);
    thrust::host_vector<float> h_output(num_items);
    thrust::host_vector<float> h_output_std(num_items);
    thrust::host_vector<float> h_output_thurst(num_items);
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<float> d_input = h_input;
    thrust::device_vector<float> d_output(num_items);
    INFO("Testing: 2^" << log_size);

    exclusive_scan_cpu(to_span(h_input), to_span(h_output));
    std::exclusive_scan(h_input.begin(), h_input.end(), h_output_std.begin(), float{});
    thrust::exclusive_scan(h_input.begin(), h_input.end(), h_output_thurst.begin());
    thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin()); // synchronous
    check_results(d_output, h_output_std);
    check_results(h_output_thurst, h_output_std);
    check_results(h_output, h_output_std);
    //---------------------------------------------------------------------------------------------
    // exclusive_scan kernel with atomic operations
    using namespace scan_scan_accumulate;
    constexpr int                num_threads_per_block = BlockDim;
    auto                         num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    //---------------------------------------------------------------------------------------------
    // Exclusive scan kernel with double-buffering - Strategy: Scan-Scan-Accumulate
    {
        scan_double_buffering_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive scan to partial_sums
        thrust::exclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel<<<num_blocks, num_threads_per_block>>>(to_span(partial_sums),
                                                                    to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std);
    }
}

} // namespace exclusive_scan::kogge_stone::scan_scan_accumulate

TEST_CASE("exclusive_scan_cpu", "[exclusive_scan][cpu][benchmark]") {
    auto                       num_items = 1u << GENERATE(range(18, 22)); // 2^18 to 2^22
    thrust::host_vector<float> h_input(num_items, 3.14f);
    thrust::host_vector<float> h_output(num_items);
    BENCHMARK("exclusive_scan_cpu | num_items: " + std::to_string(num_items)) { //
        return exclusive_scan_cpu(to_span(h_input), to_span(h_output));
    };
}
