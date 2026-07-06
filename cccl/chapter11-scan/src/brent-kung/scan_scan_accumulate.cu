// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp"                // check_results
#include "host_utils.hpp"                  // CHECK_CUDA_ERROR
#include "scan_scan_accumulate_kernel.cuh" // scan_baseline_kernel
#include "span_utils.hpp"                  // to_span

#include <catch2/catch_test_macros.hpp>                      // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp>        // GENERATE
#include <catch2/matchers/catch_matchers_floating_point.hpp> // REQUIRE_THAT
#include <cuda/cmath>                                        // ceil_div
#include <numeric>                                           // std::accumulate
#include <thrust/device_vector.h>                            // thrust::device_vector
#include <thrust/generate.h>                                 // thrust::generate
#include <thrust/host_vector.h>                              // thrust::host_vector
#include <thrust/random.h>                                   // thrust::uniform_int_distribution

namespace inclusive_scan::brent_kung::scan_scan_accumulate {

TEST_CASE("inclusive_scan (scan_scan_accumulate) correctness",
          "[inclusive_scan][brent_kung][scan_scan_accumulate][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 1);

    auto                       log_size  = GENERATE(range(18, 21)); // 2^18 to 2^21
    auto                       num_items = 1u << log_size;          // 2^log_size
    thrust::host_vector<float> h_input(num_items);
    thrust::host_vector<float> h_output_std_1(num_items);
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<float> d_input = h_input;
    thrust::device_vector<float> d_output(num_items);
    INFO("Testing: 2^" << log_size);

    std::inclusive_scan(h_input.begin(), h_input.end(), h_output_std_1.begin());
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel (baseline) - Strategy: Scan-Scan-Accumulate
    {
        constexpr int num_elements_per_block = 2 * BlockDim;
        auto          num_blocks = cuda::ceil_div(d_input.size(), num_elements_per_block);
        thrust::device_vector<float> partial_sums(num_blocks);
        scan_baseline_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                       to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel_x2<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std_1);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with shared memory - Strategy: Scan-Scan-Accumulate
    {
        constexpr int num_elements_per_block = 2 * BlockDim;
        auto          num_blocks = cuda::ceil_div(d_input.size(), num_elements_per_block);
        thrust::device_vector<float> partial_sums(num_blocks);
        scan_smem_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                   to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel_x2<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std_1);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with no division - Strategy: Scan-Scan-Accumulate
    {
        constexpr int num_elements_per_block = 2 * BlockDim;
        auto          num_blocks = cuda::ceil_div(d_input.size(), num_elements_per_block);
        thrust::device_vector<float> partial_sums(num_blocks);
        scan_no_div_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                     to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel_x2<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std_1);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with warp shuffle - Strategy: Scan-Scan-Accumulate
    {
        auto                         num_blocks = cuda::ceil_div(d_input.size(), BlockDim);
        thrust::device_vector<float> partial_sums(num_blocks);
        scan_with_warp_shuffle_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                                to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std_1);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with warp shuffle and coarsening - Strategy: Scan-Scan-Accumulate
    {
        constexpr int num_elements_per_block = CoarseFactor * BlockDim;
        auto          num_blocks = cuda::ceil_div(d_input.size(), num_elements_per_block);
        thrust::device_vector<float> partial_sums(num_blocks);
        scan_with_coarsening_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                              to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_coarsening_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums),
                                                                  to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std_1);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with warp shuffle and coarsening - Strategy: Scan-Scan-Accumulate
    {
        constexpr int num_elements_per_block = CoarseFactor * BlockDim;
        auto          num_blocks = cuda::ceil_div(d_input.size(), num_elements_per_block);
        thrust::device_vector<float> partial_sums(num_blocks);
        scan_with_register_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_span(d_input), to_span(d_output), to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_coarsening_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums),
                                                                  to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std_1);
    }
}

} // namespace inclusive_scan::brent_kung::scan_scan_accumulate
