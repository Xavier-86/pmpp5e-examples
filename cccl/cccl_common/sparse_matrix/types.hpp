// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include <cuda/std/mdspan>      // cuda::std::mdspan
#include <cuda/std/span>        // cuda::std::span
#include <thrust/host_vector.h> // thrust::host_vector

//-------------------------------------------------------------------------------------------------
// COO Matrix

template <typename idx_t, typename value_t>
struct COOMatrixView {
    int                      num_rows, num_cols, nnz;
    cuda::std::span<idx_t>   rows;
    cuda::std::span<idx_t>   columns;
    cuda::std::span<value_t> values;
};

using coo_matrix_view_t = COOMatrixView<int, float>;

template <typename idx_t, typename value_t>
struct COOMatrixHost {
    int                          num_rows, num_cols, nnz;
    thrust::host_vector<idx_t>   rows{thrust::host_vector<idx_t>(nnz)};
    thrust::host_vector<idx_t>   columns{thrust::host_vector<idx_t>(nnz)};
    thrust::host_vector<value_t> values{thrust::host_vector<value_t>(nnz)};
};

using coo_matrix_host_t = COOMatrixHost<int, float>;

//-------------------------------------------------------------------------------------------------
// CSR Matrix

template <typename idx_t, typename value_t>
struct CSRMatrixView {
    int                      num_rows, num_cols, nnz;
    cuda::std::span<idx_t>   row_offsets;
    cuda::std::span<idx_t>   columns;
    cuda::std::span<value_t> values;
};

using csr_matrix_view_t = CSRMatrixView<int, float>;

template <typename idx_t, typename value_t>
struct CSRMatrixHost {
    int                          num_rows, num_cols, nnz;
    thrust::host_vector<idx_t>   row_offsets{thrust::host_vector<idx_t>(num_rows + 1)};
    thrust::host_vector<idx_t>   columns{thrust::host_vector<idx_t>(nnz)};
    thrust::host_vector<value_t> values{thrust::host_vector<value_t>(nnz)};
};

using csr_matrix_host_t = CSRMatrixHost<int, float>;

//-------------------------------------------------------------------------------------------------
// CSC Matrix

template <typename idx_t, typename value_t>
struct CSCMatrixView {
    int                      num_rows, num_cols, nnz;
    cuda::std::span<idx_t>   column_offsets;
    cuda::std::span<idx_t>   rows;
    cuda::std::span<value_t> values;
};

using csc_matrix_view_t = CSCMatrixView<int, float>;

template <typename idx_t, typename value_t>
struct CSCMatrixHost {
    int                          num_rows, num_cols, nnz;
    thrust::host_vector<idx_t>   column_offsets{thrust::host_vector<idx_t>(num_cols + 1)};
    thrust::host_vector<idx_t>   rows{thrust::host_vector<idx_t>(nnz)};
    thrust::host_vector<value_t> values{thrust::host_vector<value_t>(nnz)};
};

using csc_matrix_host_t = CSCMatrixHost<int, float>;

//-------------------------------------------------------------------------------------------------
// Ellpack Matrix

template <typename T>
using ell_matrix_t = cuda::std::mdspan<T, cuda::std::dextents<int, 2>, cuda::std::layout_left>;

template <typename idx_t, typename value_t>
struct ELLMatrixView {
    int                  num_rows, num_cols, nnz, max_nnz_per_row;
    cuda::std::span<int> nnz_per_row;
    ell_matrix_t<int>    columns;
    ell_matrix_t<float>  values;
};

using ell_matrix_view_t = ELLMatrixView<int, float>;

template <typename idx_t, typename value_t>
struct ELLMatrixHost {
    int                          num_rows, num_cols, nnz, max_nnz_per_row{};
    thrust::host_vector<idx_t>   nnz_per_row{thrust::host_vector<idx_t>(num_rows)};
    thrust::host_vector<idx_t>   columns{};
    thrust::host_vector<value_t> values{};
};

using ell_matrix_host_t = ELLMatrixHost<int, float>;

//-------------------------------------------------------------------------------------------------
// JDS Matrix

template <typename idx_t, typename value_t>
struct JDSMatrixView {
    int                      num_rows, num_cols, nnz, max_nnz_per_row;
    cuda::std::span<idx_t>   nnz_per_row;
    cuda::std::span<idx_t>   row_permutation;
    cuda::std::span<idx_t>   iter_ptrs;
    cuda::std::span<idx_t>   columns;
    cuda::std::span<value_t> values;
};

using jds_matrix_view_t = JDSMatrixView<int, float>;

template <typename idx_t, typename value_t>
struct JDSMatrixHost {
    int                          num_rows, num_cols, nnz, max_nnz_per_row{};
    thrust::host_vector<idx_t>   nnz_per_row{thrust::host_vector<idx_t>(num_rows)};
    thrust::host_vector<idx_t>   row_permutation{thrust::host_vector<idx_t>(num_rows)};
    thrust::host_vector<idx_t>   iter_ptrs{};
    thrust::host_vector<idx_t>   columns{thrust::host_vector<idx_t>(nnz)};
    thrust::host_vector<value_t> values{thrust::host_vector<value_t>(nnz)};
};

using jds_matrix_host_t = JDSMatrixHost<int, float>;
