// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "nvbench_utils.hpp"         // stopping_criterion("fixed");
#include "span_utils.hpp"            // to_span
#include "sparse_matrix/parsing.hpp" // mtx_csr_parsing
#include "spmv_coo_kernel.cuh"       // spmv_coo_kernel
#include "spmv_csr_kernel.cuh"       // spmv_csr_kernel
#include "spmv_ell_kernel.cuh"       // spmv_ell_kernel
#include "spmv_jds_kernel.cuh"       // spmv_jds_kernel

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <string_view>            // std::string_view
#include <thrust/device_vector.h> // thrust::device_vector

//-------------------------------------------------------------------------------------------------
// SPMV CSR Kernel

void spmv_csr_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name = state.get_string("Matrix Name");
    auto [num_rows, num_cols, nnz, h_offsets, h_columns, h_values] = mtx_csr_parsing(matrix_name);
    thrust::device_vector<int>   d_offsets                         = h_offsets;
    thrust::device_vector<int>   d_columns                         = h_columns;
    thrust::device_vector<float> d_values                          = h_values;
    thrust::device_vector<float> d_x(num_cols, 3.14f);
    thrust::device_vector<float> d_y(num_rows);
    csr_matrix_view_t            d_csr_matrix_view{num_rows,           num_cols,           nnz,
                                        to_span(d_offsets), to_span(d_columns), to_span(d_values)};
    constexpr int                num_threads_per_block = 1024;
    auto                         num_blocks = cuda::ceil_div(num_rows, num_threads_per_block);
    state.add_global_memory_reads<int>(num_rows + 1 + nnz);
    state.add_global_memory_reads<float>(nnz + num_cols);
    state.add_global_memory_writes<float>(num_rows);
    state.exec([&](nvbench::launch&) {
        spmv_csr_kernel<<<num_blocks, num_threads_per_block>>>(d_csr_matrix_view, to_span(d_x),
                                                               to_span(d_y));
    });
}
NVBENCH_BENCH(spmv_csr_kernel_benchmark)
    .add_string_axis("Matrix Name",
                     {"../data/bcsstk30.mtx", "../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// SPMV COO Kernel

void spmv_coo_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                                = state.get_string("Matrix Name");
    auto [num_rows, num_cols, nnz, h_rows, h_columns, h_values] = mtx_coo_parsing(matrix_name);
    thrust::device_vector<int>   d_rows                         = h_rows;
    thrust::device_vector<int>   d_columns                      = h_columns;
    thrust::device_vector<float> d_values                       = h_values;
    thrust::device_vector<float> d_x(num_cols, 3.14f);
    thrust::device_vector<float> d_y(num_rows, 0.0f);
    coo_matrix_view_t            d_coo_matrix_view{num_rows,        num_cols,           nnz,
                                        to_span(d_rows), to_span(d_columns), to_span(d_values)};
    constexpr int                num_threads_per_block = 1024;
    auto                         num_blocks            = cuda::ceil_div(nnz, num_threads_per_block);
    state.add_global_memory_reads<int>(nnz * 2);
    state.add_global_memory_reads<float>(nnz + num_cols);
    state.add_global_memory_writes<float>(num_rows);
    state.exec([&](nvbench::launch&) {
        spmv_coo_kernel<<<num_blocks, num_threads_per_block>>>(d_coo_matrix_view, to_span(d_x),
                                                               to_span(d_y));
    });
}
NVBENCH_BENCH(spmv_coo_kernel_benchmark)
    .add_string_axis("Matrix Name",
                     {"../data/bcsstk30.mtx", "../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// SPMV Ell Kernel

void spmv_ell_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name               = state.get_string("Matrix Name");
    auto [num_rows, num_cols, nnz, max_nnz_per_row, h_nnz_per_row, h_columns,
          h_values]                            = mtx_ellpack_parsing(matrix_name);
    thrust::device_vector<int>   d_nnz_per_row = h_nnz_per_row;
    thrust::device_vector<int>   d_columns     = h_columns;
    thrust::device_vector<float> d_values      = h_values;
    thrust::device_vector<float> d_x(num_cols, 3.14f);
    thrust::device_vector<float> d_y(num_rows, 0.0f);
    ell_matrix_view_t            d_ell_matrix_view{num_rows,
                                        num_cols,
                                        nnz,
                                        max_nnz_per_row,
                                        to_span(d_nnz_per_row),
                                        to_ell_mdspan(d_columns, num_rows, max_nnz_per_row),
                                        to_ell_mdspan(d_values, num_rows, max_nnz_per_row)};
    constexpr int                num_threads_per_block = 1024;
    auto                         num_blocks = cuda::ceil_div(num_rows, num_threads_per_block);
    state.add_global_memory_reads<int>(num_rows + nnz);
    state.add_global_memory_reads<float>(nnz + num_cols);
    state.add_global_memory_writes<float>(num_rows);
    state.exec([&](nvbench::launch&) {
        spmv_ell_kernel<<<num_blocks, num_threads_per_block>>>(d_ell_matrix_view, to_span(d_x),
                                                               to_span(d_y));
    });
}
NVBENCH_BENCH(spmv_ell_kernel_benchmark)
    .add_string_axis("Matrix Name", {"../data/bcsstk30.mtx", "../data/roadNet-CA.mtx"})
    .set_stopping_criterion("fixed");
// Ellpack needs 64-bit indices for "../data/loc-Gowalla.mtx",  "../data/com-Youtube.mtx"

//-------------------------------------------------------------------------------------------------
// SPMV JDS Kernel

void spmv_jds_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                   = state.get_string("Matrix Name");
    auto [num_rows, num_cols, nnz, max_nnz_per_row, h_nnz_per_row, h_row_permutation, h_iter_ptrs,
          h_columns, h_values]                     = mtx_jds_parsing(matrix_name);
    thrust::device_vector<int>   d_nnz_per_row     = h_nnz_per_row;
    thrust::device_vector<int>   d_row_permutation = h_row_permutation;
    thrust::device_vector<int>   d_iter_ptrs       = h_iter_ptrs;
    thrust::device_vector<int>   d_columns         = h_columns;
    thrust::device_vector<float> d_values          = h_values;
    thrust::device_vector<float> d_x(num_cols, 3.14f);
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
    state.add_global_memory_reads<int>(num_rows * 2 + max_nnz_per_row + nnz);
    state.add_global_memory_reads<float>(nnz + num_cols);
    state.add_global_memory_writes<float>(num_rows);
    state.exec([&](nvbench::launch&) {
        spmv_jds_kernel<<<num_blocks, num_threads_per_block>>>(d_jds_matrix_view, to_span(d_x),
                                                               to_span(d_y));
    });
}
NVBENCH_BENCH(spmv_jds_kernel_benchmark)
    .add_string_axis("Matrix Name",
                     {"../data/bcsstk30.mtx", "../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");
