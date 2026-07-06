// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp" // check_result
#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "kernel.cuh"       // matrix_multiplication_smem_tiling_kernel
#include "span_utils.hpp"   // to_mdspan

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cublas_v2.h>                                // cublasCreate
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("matrix multiplication advanced correctness",
          "[matrix_multiplication][advanced][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 1);

    auto                       M      = GENERATE(64, 128, 256);
    auto                       N      = GENERATE(64, 128, 256);
    auto                       K      = GENERATE(64, 128, 256);
    auto                       A_size = M * K;
    auto                       B_size = K * N;
    auto                       C_size = M * N;
    thrust::host_vector<float> h_A(A_size);
    thrust::host_vector<float> h_B(B_size);
    thrust::host_vector<float> h_C(C_size, 0);
    thrust::generate(h_A.begin(), h_A.end(), [&] { return dist(rng); });
    thrust::generate(h_B.begin(), h_B.end(), [&] { return dist(rng); });
    matrix_multiplication_tiling_cpu(to_mdspan(h_A, M, K), to_mdspan(h_B, K, N),
                                     to_mdspan(h_C, M, N));
    // --------------------------------------------------------------------------------------------
    thrust::device_vector<float> d_A = h_A;
    thrust::device_vector<float> d_B = h_B;
    //---------------------------------------------------------------------------------------------
    // Matrix multiplication CUBLAS
    {
        thrust::device_vector<float> d_C(C_size, 0.0f);
        auto                         A_ptr = thrust::raw_pointer_cast(d_A.data());
        auto                         B_ptr = thrust::raw_pointer_cast(d_B.data());
        auto                         C_ptr = thrust::raw_pointer_cast(d_C.data());
        float                        alpha = 1.0f;
        float                        beta  = 0.0f;
        cublasHandle_t               handle;
        REQUIRE_CUBLAS(cublasCreate(&handle));
        // cuBLAS assumes column-major layouts
        // A (row-major)    * B (row-major)    = C (row-major)    ->
        // B (row-major)^T  * A (row-major)^T  = C (row-major)^T  ->
        // B (column-major) * A (column-major) = C (column-major)
        REQUIRE_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B_ptr,
                                   /*ldb=*/N, A_ptr, /*lda=*/K, &beta, C_ptr, /*ldc=*/N));
        REQUIRE_CUBLAS(cublasDestroy(handle));
        check_results(d_C, h_C);
    }
    //---------------------------------------------------------------------------------------------
    // Matrix multiplication with shared memory tiling kernel
    {
        thrust::device_vector<float> d_C(C_size, 0.0f);
        dim3                         num_threads_per_block(TileDim, TileDim);
        dim3 num_blocks(cuda::ceil_div(N, TileDim), cuda::ceil_div(M, TileDim)); // X: N, Y: M
        matrix_multiplication_smem_tiling_kernel<<<num_blocks, num_threads_per_block>>>(
            to_mdspan(d_A, M, K), to_mdspan(d_B, K, N), to_mdspan(d_C, M, N));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_C, h_C);
    }
    dim3 num_blocks(cuda::ceil_div(N, TileDim_N), cuda::ceil_div(M, TileDim_M)); // X: N, Y: M
    //---------------------------------------------------------------------------------------------
    // Matrix multiplication with shared memory tiling and single thread tile kernel
    {
        using namespace single_thread_tiling;
        thrust::device_vector<float> d_C(C_size, 0.0f);
        matrix_multiplication_single_thread_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, M, K), to_mdspan(d_B, K, N), to_mdspan(d_C, M, N));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_C, h_C);
    }
    //---------------------------------------------------------------------------------------------
    // Matrix multiplication with tiling and multiple registers kernel
    {
        using namespace multiple_thread_tiling;
        thrust::device_vector<float> d_C(C_size, 0.0f);
        matrix_multiplication_multiple_thread_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, M, K), to_mdspan(d_B, K, N), to_mdspan(d_C, M, N));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_C, h_C);
    }
    //---------------------------------------------------------------------------------------------
    // Matrix multiplication with tiling and registers reuse kernel
    {
        using namespace multiple_thread_tiling;
        thrust::device_vector<float> d_C(C_size, 0.0f);
        matrix_multiplication_multiple_thread_tiling_register_reuse_kernel //
            <<<num_blocks, BlockDim>>>(to_mdspan(d_A, M, K), to_mdspan(d_B, K, N),
                                       to_mdspan(d_C, M, N));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_C, h_C);
    }
    //---------------------------------------------------------------------------------------------
    // Matrix multiplication with warp tiling
    {
        using namespace warp_tiling;
        thrust::device_vector<float> d_C(C_size, 0.0f);
        matrix_multiplication_warp_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, M, K), to_mdspan(d_B, K, N), to_mdspan(d_C, M, N));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_C, h_C);
    }
    //---------------------------------------------------------------------------------------------
    // Matrix multiplication with warp and thread tiling
    {
        using namespace warp_tiling;
        thrust::device_vector<float> d_C(C_size, 0.0f);
        matrix_multiplication_warp_thread_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, M, K), to_mdspan(d_B, K, N), to_mdspan(d_C, M, N));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_C, h_C);
    }
    //---------------------------------------------------------------------------------------------
    // Matrix multiplication with software pipelining
    {
        using namespace warp_tiling;
        thrust::device_vector<float> d_C(C_size, 0.0f);
        matrix_multiplication_software_pipelining_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, M, K), to_mdspan(d_B, K, N), to_mdspan(d_C, M, N));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        check_results(d_C, h_C);
    }
}

TEST_CASE("matrix_multiplication_tiling_cpu", "[matrix_multiplication][advanced][benchmark]") {
    auto                       N = 1u << GENERATE(range(8, 11)); // 2^8 to 2^10
    thrust::host_vector<float> h_A(N * N, 3.14f);
    thrust::host_vector<float> h_B(N * N, 3.14f);
    thrust::host_vector<float> h_C(N * N, 0);
    BENCHMARK("matrix_multiplication_tiling_cpu | size: " + std::to_string(N) + "x" +
              std::to_string(N) + "x" + std::to_string(N)) { //
        matrix_multiplication_tiling_cpu(to_mdspan(h_A, N, N), to_mdspan(h_B, N, N),
                                         to_mdspan(h_C, N, N));
    };
}
