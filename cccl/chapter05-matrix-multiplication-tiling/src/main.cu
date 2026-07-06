// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp" // check_result
#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "kernel.cuh"       // matrix_multiplication_kernel
#include "mdspan_utils.hpp" // to_mdspan

#include <cassert>                                    // assert
#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("matrix_multiplication correctness", "[matrix_multiplication][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 10);

    auto N = 1u << GENERATE(range(7, 10)); // 2^7 to 2^10
    assert(N % TileDim == 0);
    thrust::host_vector<float> h_A(N * N);
    thrust::host_vector<float> h_B(N * N);
    thrust::host_vector<float> h_C(N * N, 0);
    thrust::generate(h_A.begin(), h_A.end(), [&] { return dist(rng); });
    thrust::generate(h_B.begin(), h_B.end(), [&] { return dist(rng); });
    auto h_A_mdspan = to_mdspan(h_A, N, N);
    auto h_B_mdspan = to_mdspan(h_B, N, N);
    auto h_C_mdspan = to_mdspan(h_C, N, N);
    matrix_multiplication_cpu(h_A_mdspan, h_B_mdspan, h_C_mdspan);

    thrust::host_vector<float> h_C_tiling(N * N, 0);
    matrix_multiplication_tiling_cpu(h_A_mdspan, h_B_mdspan, to_mdspan(h_C_tiling, N, N));

    check_results(h_C_tiling, h_C);
    //---------------------------------------------------------------------------------------------
    // GPU Matrix Multiplication
    thrust::device_vector<float> d_A = h_A;
    thrust::device_vector<float> d_B = h_B;
    thrust::device_vector<float> d_C(N * N, 0);
    dim3                         num_threads_per_block(32, 32);
    dim3                         num_blocks(cuda::ceil_div(N, num_threads_per_block.x),
                                            cuda::ceil_div(N, num_threads_per_block.y));
    matrix_multiplication_tiling_kernel<<<num_blocks, num_threads_per_block>>>(
        to_mdspan(d_A, N, N), to_mdspan(d_B, N, N), to_mdspan(d_C, N, N));
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());

    check_results(d_C, h_C);
}

TEST_CASE("matrix_multiplication_cpu", "[matrix_multiplication][cpu][benchmark]") {
    auto                       N = 1u << GENERATE(range(7, 10)); // 2^7 to 2^10
    thrust::host_vector<float> h_A(N * N, 3.14f);
    thrust::host_vector<float> h_B(N * N, 3.14f);
    thrust::host_vector<float> h_C(N * N);
    BENCHMARK("matrix_multiplication_cpu: " + std::to_string(N) + "x" + std::to_string(N)) { //
        matrix_multiplication_cpu(to_mdspan(h_A, N, N), to_mdspan(h_B, N, N), to_mdspan(h_C, N, N));
    };
    BENCHMARK("matrix_multiplication_tiling_cpu") { //
        matrix_multiplication_tiling_cpu(to_mdspan(h_A, N, N), to_mdspan(h_B, N, N),
                                         to_mdspan(h_C, N, N));
    };
}
