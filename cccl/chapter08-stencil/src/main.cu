// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp" // check_result
#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "kernel.cuh"       // stencil_kernel
#include "mdspan_utils.hpp" // to_mdspan

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/fill.h>                              // thrust::fill
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("stencil correctness", "[stencil][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 100);

    auto                       N    = GENERATE(64, 128, 256);
    auto                       size = N * N * N;
    thrust::host_vector<float> h_input(size);
    thrust::host_vector<float> h_output(size);
    thrust::generate(h_input.begin(), h_input.end(), [&] { return dist(rng); });
    stencil_cpu(to_mdspan(h_input, N, N, N), to_mdspan(h_output, N, N, N));

    thrust::device_vector<float> d_input = h_input;
    thrust::device_vector<float> d_output(size, 0.0f);
    auto                         d_input_mdspan  = to_mdspan(d_input, N, N, N);
    auto                         d_output_mdspan = to_mdspan(d_output, N, N, N);
    // -----------------------------------------------------------------------------------------
    // stencil kernel (base)
    {
        auto num_blocks_1D = cuda::ceil_div(N, BlockDim);
        dim3 num_blocks(num_blocks_1D, num_blocks_1D, num_blocks_1D);
        dim3 num_threads_per_block(BlockDim, BlockDim, BlockDim);
        stencil_kernel<<<num_blocks, num_threads_per_block>>>(d_input_mdspan, d_output_mdspan);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output);
    }
    // -------------------------------------------------------------------------------------------
    // stencil kernel with shared memory
    auto num_blocks_1D = cuda::ceil_div(N, OutTileDim);
    auto num_blocks    = dim3(num_blocks_1D, num_blocks_1D, num_blocks_1D);
    {
        thrust::fill(d_output.begin(), d_output.end(), 0.0f);
        dim3 num_threads_per_block(BlockDim, BlockDim, BlockDim);
        stencil_smem_kernel<<<num_blocks, num_threads_per_block>>>(d_input_mdspan, d_output_mdspan);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output);
    }
    // -------------------------------------------------------------------------------------------
    // stencil kernel with shared memory and coarsening
    {
        thrust::fill(d_output.begin(), d_output.end(), 0.0f);
        auto num_threads_per_block = dim3(BlockDimCoarse, BlockDimCoarse);
        stencil_smem_coarsening_kernel<<<num_blocks, num_threads_per_block>>>(d_input_mdspan,
                                                                              d_output_mdspan);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output);
    }
    // -------------------------------------------------------------------------------------------
    // stencil kernel with shared memory and register coarsening
    {
        thrust::fill(d_output.begin(), d_output.end(), 0.0f);
        auto num_threads_per_block = dim3(BlockDimCoarse, BlockDimCoarse);
        stencil_smem_reg_coarsening_kernel<<<num_blocks, num_threads_per_block>>>(d_input_mdspan,
                                                                                  d_output_mdspan);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_output, h_output);
    }
}

TEST_CASE("stencil_cpu", "[stencil][cpu][benchmark]") {
    auto                       N    = 1u << GENERATE(range(6, 8)); // 2^6 to 2^8
    auto                       size = N * N * N;
    thrust::host_vector<float> h_input(size, 3.14f);
    thrust::host_vector<float> h_output(size);
    BENCHMARK("stencil_cpu | size: " + std::to_string(N) + "x" + std::to_string(N)) { //
        stencil_cpu(to_mdspan(h_input, N, N, N), to_mdspan(h_output, N, N, N));
    };
}
