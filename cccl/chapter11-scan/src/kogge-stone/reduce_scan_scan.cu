// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp"            // check_results
#include "host_utils.hpp"              // CHECK_CUDA_ERROR
#include "reduce_scan_scan_kernel.cuh" // reduce_kernel
#include "scan_common.cuh"             // float
#include "span_utils.hpp"              // to_span

#include <catch2/catch_test_macros.hpp>                      // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp>        // GENERATE
#include <catch2/matchers/catch_matchers_floating_point.hpp> // REQUIRE_THAT
#include <cuda/cmath>                                        // ceil_div
#include <numeric>                                           // std::inclusive_scan
#include <thrust/device_vector.h>                            // thrust::device_vector
#include <thrust/generate.h>                                 // thrust::generate
#include <thrust/host_vector.h>                              // thrust::host_vector
#include <thrust/random.h>                                   // thrust::uniform_int_distribution

namespace inclusive_scan::kogge_stone::reduce_scan_scan {

TEST_CASE("inclusive_scan (reduce_scan_scan) correctness",
          "[inclusive_scan][kogge_stone][reduce_scan_scan][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 1);

    auto                       log_size  = GENERATE(range(18, 21)); // 2^18 to 2^25
    auto                       num_items = 1u << log_size;          // 2^log_size
    thrust::host_vector<float> h_input(num_items);
    thrust::host_vector<float> h_output_std(num_items);
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    thrust::device_vector<float> d_input = h_input;
    thrust::device_vector<float> d_output(num_items);
    INFO("Testing: 2^" << log_size);

    std::inclusive_scan(h_input.begin(), h_input.end(), h_output_std.begin());
    //---------------------------------------------------------------------------------------------
    // inclusive_scan kernel with atomic operations
    constexpr int                num_threads_per_block = BlockDim;
    auto                         num_blocks = cuda::ceil_div(d_input.size(), num_threads_per_block);
    constexpr int                num_threads_per_block_reduce = BlockDimReduce;
    thrust::device_vector<float> partial_sums(num_blocks);
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with shared memory - Strategy: Reduce-Scan-Scan
    {
        reduce_kernel<<<num_blocks, num_threads_per_block_reduce>>>(to_span(d_input),
                                                                    to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive_scan scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(), partial_sums.begin());
        scan_smem_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with double-buffering - Strategy: Reduce-Scan-Scan
    {
        reduce_kernel<<<num_blocks, num_threads_per_block_reduce>>>(to_span(d_input),
                                                                    to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive_scan scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(), partial_sums.begin());
        scan_double_buffering_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with double-buffering - Strategy: Reduce-Scan-Scan
    {
        reduce_warp_shuffle_kernel<<<num_blocks, num_threads_per_block_reduce>>>(
            to_span(d_input), to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive_scan scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(), partial_sums.begin());
        scan_with_warp_shuffle_kernel<<<num_blocks, num_threads_per_block>>>(
            to_span(d_input), to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with warp shuffle and coarsening - Strategy: Reduce-Scan-Scan
    {
        auto elements_per_block = num_threads_per_block * CoarseFactor;
        auto num_blocks_1       = cuda::ceil_div(num_items, elements_per_block);
        reduce_with_coarsening_kernel<<<num_blocks_1, num_threads_per_block_reduce>>>(
            to_span(d_input), to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive_scan scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(), partial_sums.begin());
        scan_with_coarsening_kernel<<<num_blocks_1, num_threads_per_block>>>(
            to_span(d_input), to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std);
    }
    //---------------------------------------------------------------------------------------------
    // Inclusive scan kernel with warp shuffle and register tiling - Strategy: Reduce-Scan-Scan
    {
        auto elements_per_block = num_threads_per_block * CoarseFactor;
        auto num_blocks_1       = cuda::ceil_div(num_items, elements_per_block);
        reduce_with_coarsening_kernel<<<num_blocks_1, num_threads_per_block_reduce>>>(
            to_span(d_input), to_span(partial_sums));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        // recursively apply inclusive_scan scan to partial_sums
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(), partial_sums.begin());
        scan_with_register_tiling_kernel<<<num_blocks_1, num_threads_per_block>>>(
            to_span(d_input), to_span(partial_sums), to_span(d_output));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std);
    }
    //-------------------------------------------------------------------------------------------------
    // Inclusive scan kernel single pass - Strategy: Reduce-Scan-Scan
    {
        auto                       elements_per_block = num_threads_per_block * CoarseFactorTiling;
        auto                       num_blocks_1 = cuda::ceil_div(num_items, elements_per_block);
        thrust::device_vector<int> block_counter(1, 0);
        thrust::device_vector<int> flags(num_blocks_1, 0);
        scan_single_pass_kernel<<<num_blocks_1, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(partial_sums), to_span(block_counter),
            to_span(flags));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std);
    }
    //-------------------------------------------------------------------------------------------------
    {
        // Inclusive scan kernel single pass with decoupled look-back - Strategy: ReduceScan-Scan
        auto                       elements_per_block = num_threads_per_block * CoarseFactorTiling;
        auto                       num_blocks_1 = cuda::ceil_div(num_items, elements_per_block);
        thrust::device_vector<int> block_counter(1, 0);
        thrust::device_vector<uint64_t> flags(num_blocks_1, 0);
        scan_single_pass_decoupled_kernel<<<num_blocks_1, num_threads_per_block>>>(
            to_span(d_input), to_span(d_output), to_span(block_counter), to_span(flags));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output_std);
    }
}

} // namespace inclusive_scan::kogge_stone::reduce_scan_scan
