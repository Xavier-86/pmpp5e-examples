// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp"          // check_result
#include "host_utils.hpp"            // CHECK_CUDA_ERROR
#include "span_utils.hpp"            // to_span
#include "sparse_matrix/parsing.hpp" // mtx_csr_parsing
#include "sparse_matrix/types.hpp"   // csr_matrix_host_t
#include "spmv_csr_kernel.cuh"       // spmv_csr_kernel

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_real_distribution

TEST_CASE("SpMV CSR correctness", "[SpMV][CSR][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::string_view matrix_name = GENERATE("../data/1138_bus.mtx", "../data/nasa4704.mtx",
                                            "../data/mosfet2.mtx");

    auto [num_rows, num_cols, nnz, h_offsets, h_columns, h_values] = mtx_csr_parsing(matrix_name);
    thrust::host_vector<float> h_x(num_cols);
    thrust::host_vector<float> h_y(num_rows, 0.0f);
    thrust::generate(h_x.begin(), h_x.end(), [&] { return dist(rng); });
    csr_matrix_view_t h_csr_matrix_view{num_rows,           num_cols,           nnz,
                                        to_span(h_offsets), to_span(h_columns), to_span(h_values)};
    spmv_csr_cpu(h_csr_matrix_view, to_span(h_x), to_span(h_y));

    thrust::device_vector<int>   d_offsets = h_offsets;
    thrust::device_vector<int>   d_columns = h_columns;
    thrust::device_vector<float> d_values  = h_values;
    thrust::device_vector<float> d_x       = h_x;
    thrust::device_vector<float> d_y(num_rows, 0.0f);
    csr_matrix_view_t            d_csr_matrix_view{num_rows,           num_cols,           nnz,
                                        to_span(d_offsets), to_span(d_columns), to_span(d_values)};
    constexpr int                num_threads_per_block = 1024;
    auto                         num_blocks = cuda::ceil_div(num_rows, num_threads_per_block);
    spmv_csr_kernel<<<num_blocks, num_threads_per_block>>>(d_csr_matrix_view, to_span(d_x),
                                                           to_span(d_y));
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
    check_results(d_y, h_y, 0.01f);
}

TEST_CASE("spmv_csr_cpu", "[SpMV_CSR][cpu][benchmark]") {
    std::string_view matrix_name = GENERATE("../data/nasa4704.mtx", "../data/mosfet2.mtx");
    auto [num_rows, num_cols, nnz, h_offsets, h_columns, h_values] = mtx_csr_parsing(matrix_name);
    csr_matrix_view_t          h_csr_matrix_view{num_rows,           num_cols,           nnz,
                                        to_span(h_offsets), to_span(h_columns), to_span(h_values)};
    thrust::host_vector<float> h_x(num_cols, 3.14f);
    thrust::host_vector<float> h_y(num_rows);
    BENCHMARK("spmv_csr_cpu | matrix: " + std::string{matrix_name}) { //
        spmv_csr_cpu(h_csr_matrix_view, to_span(h_x), to_span(h_y));
    };
}
