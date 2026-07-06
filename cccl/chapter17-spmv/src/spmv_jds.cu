// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp"          // check_result
#include "host_utils.hpp"            // CHECK_CUDA_ERROR
#include "span_utils.hpp"            // to_span
#include "sparse_matrix/parsing.hpp" // mtx_jds_parsing
#include "sparse_matrix/types.hpp"   // jds_matrix_host_t
#include "spmv_jds_kernel.cuh"       // spmv_csr_kernel

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_real_distribution

TEST_CASE("SpMV JDS correctness", "[SpMV_JDS][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0.0f, 1.0f);

    std::string_view matrix_name = GENERATE("../data/1138_bus.mtx", "../data/nasa4704.mtx",
                                            "../data/mosfet2.mtx");
    auto [num_rows, num_cols, nnz, max_nnz_per_row, h_nnz_per_row, //
          h_row_permutation, h_iter_ptrs, h_columns, h_values] = mtx_jds_parsing(matrix_name);

    thrust::host_vector<float> h_x(num_cols);
    thrust::host_vector<float> h_y(num_rows, 0.0f);
    thrust::generate(h_x.begin(), h_x.end(), [&] { return dist(rng); });
    jds_matrix_view_t h_jds_matrix_view{num_rows,
                                        num_cols,
                                        nnz,
                                        max_nnz_per_row,
                                        to_span(h_nnz_per_row),
                                        to_span(h_row_permutation),
                                        to_span(h_iter_ptrs),
                                        to_span(h_columns),
                                        to_span(h_values)};
    spmv_jds_cpu(h_jds_matrix_view, to_span(h_x), to_span(h_y));

    thrust::device_vector<int>   d_nnz_per_row     = h_nnz_per_row;
    thrust::device_vector<int>   d_row_permutation = h_row_permutation;
    thrust::device_vector<int>   d_iter_ptrs       = h_iter_ptrs;
    thrust::device_vector<int>   d_columns         = h_columns;
    thrust::device_vector<float> d_values          = h_values;
    thrust::device_vector<float> d_x               = h_x;
    thrust::device_vector<float> d_y(num_rows, 0.0f);
    jds_matrix_view_t            d_jds_matrix_view{num_rows,
                                        num_cols,
                                        nnz,
                                        max_nnz_per_row,
                                        to_span(d_nnz_per_row),
                                        to_span(d_row_permutation),
                                        to_span(d_iter_ptrs),
                                        to_span(d_columns),
                                        to_span(d_values)};
    constexpr int                num_threads_per_block = 1024;
    auto                         num_blocks = cuda::ceil_div(num_rows, num_threads_per_block);
    spmv_jds_kernel<<<num_blocks, num_threads_per_block>>>(d_jds_matrix_view, to_span(d_x),
                                                           to_span(d_y));
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
    check_results(d_y, h_y, 0.01f);
}

TEST_CASE("spmv_jds_cpu", "[SpMV_JDS][cpu][benchmark]") {
    std::string_view matrix_name = GENERATE("../data/nasa4704.mtx", "../data/mosfet2.mtx");
    auto [num_rows, num_cols, nnz, max_nnz_per_row, h_nnz_per_row, //
          h_row_permutation, h_iter_ptrs, h_columns, h_values] = mtx_jds_parsing(matrix_name);
    thrust::host_vector<float> h_x(num_cols, 3.14f);
    thrust::host_vector<float> h_y(num_rows, 0.0f);
    jds_matrix_view_t          h_jds_matrix_view{num_rows,
                                        num_cols,
                                        nnz,
                                        max_nnz_per_row,
                                        to_span(h_nnz_per_row),
                                        to_span(h_row_permutation),
                                        to_span(h_iter_ptrs),
                                        to_span(h_columns),
                                        to_span(h_values)};
    BENCHMARK("spmv_jds_cpu | matrix: " + std::string{matrix_name}) { //
        spmv_jds_cpu(h_jds_matrix_view, to_span(h_x), to_span(h_y));
    };
}
