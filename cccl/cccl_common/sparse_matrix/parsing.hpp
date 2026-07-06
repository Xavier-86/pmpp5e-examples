// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "host_utils.hpp"          // CHECK_HOST
#include "sparse_matrix/types.hpp" // jds_matrix_host_t

#include <algorithm>              // std::stable_sort
#include <cassert>                // assert
#include <charconv>               // std::from_chars
#include <cmath>                  // std::isfinite
#include <cstdint>                // int64_t
#include <cstdlib>                // std::exit
#include <filesystem>             // std::filesystem
#include <fstream>                // std::ifstream
#include <limits>                 // std::numeric_limits
#include <numeric>                // std::exclusive_scan
#include <string>                 // std::string
#include <string_view>            // std::string_view
#include <thrust/device_vector.h> // thrust::device_vector
#include <thrust/fill.h>          // thrust::fill
#include <thrust/host_vector.h>   // thrust::host_vector
#include <tuple>                  // std::tuple
#include <utility>                // std::move
#include <vector>                 // std::vector

namespace fs  = std::filesystem;

using entry_t = std::tuple<int, int, float>;

struct MtxData {
    int                  num_rows, num_cols, nnz;
    std::vector<entry_t> entries;
};

template <typename T>
inline void parse_value(const char*& start, const char* end, T& value) {
    auto pos = std::string_view{start, static_cast<size_t>(end - start)}.find_first_not_of(" \t\r");
    CHECK_HOST(pos != std::string_view::npos, "unable to parse value");
    auto start1     = start + pos;
    auto [ptr1, ec] = std::from_chars(start1, end, value);
    CHECK_HOST(ec == std::errc(), "unable to parse value");
    start = ptr1;
};

inline MtxData mtx_parsing(std::string_view file_path) {
    fs::path path(file_path);
    CHECK_HOST(path.extension() == ".mtx", "unsupported file format. Only MTX format is supported");
    std::ifstream stream(path);
    CHECK_HOST(stream, "unable to open the file");
    std::string line;
    CHECK_HOST(static_cast<bool>(std::getline(stream, line)), "empty file");
    CHECK_HOST(line.find("%%MatrixMarket matrix coordinate") != std::string::npos,
               "wrong file format");
    bool is_real    = line.find("real") != std::string::npos;
    bool is_pattern = line.find("pattern") != std::string::npos;
    CHECK_HOST(is_real || is_pattern, "only real (float) or pattern matrices are supported");
    bool is_skew_symmetric   = line.find("skew-symmetric") != std::string::npos;
    bool is_symmetric        = !is_skew_symmetric && line.find("symmetric") != std::string::npos;
    bool is_any_symmetric    = is_symmetric || is_skew_symmetric;
    auto is_blank_or_comment = [](const std::string& s) {
        auto pos = s.find_first_not_of(" \t\r\n");
        return pos == std::string::npos || s[pos] == '%';
    };
    // Skip comment/blank lines until we find the size line.
    while (std::getline(stream, line)) {
        if (!is_blank_or_comment(line)) {
            break;
        }
    }
    int         num_rows = 0, num_cols = 0, num_lines = 0;
    const auto* start = line.data();
    const auto* end   = line.data() + line.size();
    parse_value(start, end, num_rows);
    parse_value(start, end, num_cols);
    parse_value(start, end, num_lines);
    CHECK_HOST(num_lines >= 0, "wrong number of entries");
    CHECK_HOST(num_rows >= 0, "wrong number of rows");
    CHECK_HOST(num_cols >= 0, "wrong number of columns");
    CHECK_HOST(!is_any_symmetric || num_rows == num_cols, "input matrix is not square");
    int64_t nnz_capacity = is_any_symmetric ? 2 * static_cast<int64_t>(num_lines)
                                            : static_cast<int64_t>(num_lines);
    if (is_skew_symmetric) {
        nnz_capacity += num_rows;
    }
    CHECK_HOST(nnz_capacity <= std::numeric_limits<int>::max(),
               "matrix too large to fit in int-sized containers");
    std::vector<entry_t> indices_tmp(nnz_capacity);
    int                  i          = 0;
    int                  lines_read = 0;
    while (std::getline(stream, line)) {
        if (is_blank_or_comment(line)) {
            continue; // skip empty/whitespace-only and comment lines
        }
        CHECK_HOST(i < indices_tmp.size(), "more entries than declared in header");
        int         row = 0, col = 0;
        float       value = 1.0f;
        const auto* start = line.data();
        const auto* end   = line.data() + line.size();
        parse_value(start, end, row);
        parse_value(start, end, col);
        if (is_real) {
            parse_value(start, end, value);
        }
        CHECK_HOST(row > 0 && row <= num_rows, "row out of range");
        CHECK_HOST(col > 0 && col <= num_cols, "col out of range");
        CHECK_HOST(std::isfinite(value), "value is not finite");
        --row;
        --col;
        indices_tmp[i++] = {row, col, value};
        if (is_symmetric && row != col) {
            CHECK_HOST(i < indices_tmp.size(), "more entries than declared in header");
            indices_tmp[i++] = {col, row, value};
        }
        else if (is_skew_symmetric && row != col) {
            CHECK_HOST(i < indices_tmp.size(), "more entries than declared in header");
            indices_tmp[i++] = {col, row, -value};
        }
        lines_read++;
    }
    if (is_skew_symmetric) {
        CHECK_HOST(i + num_rows <= indices_tmp.size(), "more entries than declared in header");
        for (int j = 0; j < num_rows; ++j) {
            indices_tmp[i++] = {j, j, 0.0f};
        }
    }
    CHECK_HOST(lines_read == num_lines, "wrong number of lines");
    if (!is_any_symmetric) {
        CHECK_HOST(i == nnz_capacity, "wrong number of entries");
    }
    int nnz = i;
    indices_tmp.resize(nnz);
    return MtxData{num_rows, num_cols, nnz, std::move(indices_tmp)};
}

//-------------------------------------------------------------------------------------------------

inline coo_matrix_host_t mtx_coo_parsing(std::string_view file_path) {
    auto [num_rows, num_cols, nnz, indices_tmp] = mtx_parsing(file_path);
    auto sort_by_row = [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); };
    std::stable_sort(indices_tmp.begin(), indices_tmp.end(), sort_by_row);
    coo_matrix_host_t coo_matrix{num_rows, num_cols, nnz};
    for (int i = 0; i < nnz; i++) {
        auto v                = indices_tmp[i];
        coo_matrix.rows[i]    = std::get<0>(v);
        coo_matrix.columns[i] = std::get<1>(v);
        coo_matrix.values[i]  = std::get<2>(v);
    }
    return coo_matrix;
}

inline csr_matrix_host_t mtx_csr_parsing(std::string_view file_path) {
    auto [num_rows, num_cols, nnz, indices_tmp] = mtx_parsing(file_path);
    auto sort_by_row = [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); };
    std::stable_sort(indices_tmp.begin(), indices_tmp.end(), sort_by_row);
    csr_matrix_host_t csr_matrix{num_rows, num_cols, nnz};

    auto& offsets = csr_matrix.row_offsets;
    std::fill(offsets.begin(), offsets.end(), 0);
    for (auto v : indices_tmp) {
        offsets[std::get<0>(v)]++;
    }
    std::exclusive_scan(offsets.begin(), offsets.end(), offsets.begin(), 0);
    assert(offsets[num_rows] == nnz);
    for (int i = 0; i < nnz; i++) {
        auto v                = indices_tmp[i];
        csr_matrix.columns[i] = std::get<1>(v);
        csr_matrix.values[i]  = std::get<2>(v);
    }
    return csr_matrix;
}

inline csc_matrix_host_t mtx_csc_parsing(std::string_view file_path) {
    auto [num_rows, num_cols, nnz, indices_tmp] = mtx_parsing(file_path);
    auto sort_by_column                         = [](const auto& a, const auto& b) {
        return std::get<1>(a) < std::get<1>(b);
    };
    std::stable_sort(indices_tmp.begin(), indices_tmp.end(), sort_by_column);
    csc_matrix_host_t csc_matrix{num_rows, num_cols, nnz};

    auto& offsets = csc_matrix.column_offsets;
    std::fill(offsets.begin(), offsets.end(), 0);
    for (auto v : indices_tmp) {
        offsets[std::get<1>(v)]++;
    }
    std::exclusive_scan(offsets.begin(), offsets.end(), offsets.begin(), 0);
    assert(offsets[num_cols] == nnz);
    for (int i = 0; i < nnz; i++) {
        auto v               = indices_tmp[i];
        csc_matrix.rows[i]   = std::get<0>(v);
        csc_matrix.values[i] = std::get<2>(v);
    }
    return csc_matrix;
}

template <typename T>
auto to_ell_mdspan(thrust::host_vector<T>& d_input, int num_rows, int max_nnz_per_row) {
    cuda::std::dextents<int, 2> dims{num_rows, max_nnz_per_row};
    return ell_matrix_t<T>(thrust::raw_pointer_cast(d_input.data()), dims);
}

template <typename T>
auto to_ell_mdspan(thrust::device_vector<T>& d_input, int num_rows, int max_nnz_per_row) {
    cuda::std::dextents<int, 2> dims{num_rows, max_nnz_per_row};
    return ell_matrix_t<T>(thrust::raw_pointer_cast(d_input.data()), dims);
}

inline ell_matrix_host_t mtx_ellpack_parsing(std::string_view file_path) {
    auto [num_rows, num_cols, nnz, indices_tmp] = mtx_parsing(file_path);
    ell_matrix_host_t ell_matrix{num_rows, num_cols, nnz};
    auto&             ell_nnz_per_row = ell_matrix.nnz_per_row;
    thrust::fill(ell_nnz_per_row.begin(), ell_nnz_per_row.end(), 0);
    int max_nnz_per_row = 0;
    for (auto v : indices_tmp) {
        ell_nnz_per_row[std::get<0>(v)]++;
        max_nnz_per_row = std::max(max_nnz_per_row, ell_nnz_per_row[std::get<0>(v)]);
    }
    ell_matrix.max_nnz_per_row = max_nnz_per_row;
    auto full_width            = num_rows * static_cast<int64_t>(max_nnz_per_row);
    CHECK_HOST(full_width <= std::numeric_limits<int>::max(),
               "matrix too large to fit in int-sized containers");
    ell_matrix.columns.resize(full_width, -1);
    ell_matrix.values.resize(full_width, 0.0f);
    auto             ell_columns = to_ell_mdspan(ell_matrix.columns, num_rows, max_nnz_per_row);
    auto             ell_values  = to_ell_mdspan(ell_matrix.values, num_rows, max_nnz_per_row);
    std::vector<int> column_position(num_rows, 0);
    for (auto v : indices_tmp) {
        auto row              = std::get<0>(v);
        auto col              = column_position[row]++;
        ell_columns(row, col) = std::get<1>(v);
        ell_values(row, col)  = std::get<2>(v);
    }
    return ell_matrix;
}

inline jds_matrix_host_t mtx_jds_parsing(std::string_view file_path) {
    struct pair_t {
        int nnz_per_row, pos;
    };
    auto [num_rows, num_cols, nnz, indices_tmp] = mtx_parsing(file_path);
    jds_matrix_host_t jds_matrix{num_rows, num_cols, nnz};
    if (num_rows == 0) {
        jds_matrix.max_nnz_per_row = 0;
        jds_matrix.iter_ptrs.resize(1, 0);
        return jds_matrix;
    }
    // Build NNZ per row and assign indices to NNZ per row
    std::vector<pair_t> jds_nnz_per_row(num_rows);
    for (int i = 0; i < num_rows; i++) {
        jds_nnz_per_row[i] = {0, i};
    }
    for (auto v : indices_tmp) {
        jds_nnz_per_row[std::get<0>(v)].nnz_per_row++;
    }
    // - Sort NNZ per row and build original row permutation
    std::sort(jds_nnz_per_row.begin(), jds_nnz_per_row.end(),
              [&](auto x, auto y) { return x.nnz_per_row > y.nnz_per_row; });
    // Build reverse row permutation
    std::vector<int> jds_reverse_permutation(num_rows);
    for (int i = 0; i < num_rows; i++) {
        jds_matrix.nnz_per_row[i]                       = jds_nnz_per_row[i].nnz_per_row;
        jds_matrix.row_permutation[i]                   = jds_nnz_per_row[i].pos;
        jds_reverse_permutation[jds_nnz_per_row[i].pos] = i;
    }
    // Build jds_iters_ptr
    jds_matrix.max_nnz_per_row = jds_nnz_per_row[0].nnz_per_row;
    jds_matrix.iter_ptrs.resize(jds_matrix.max_nnz_per_row + 1, 0);
    auto& jds_iters_ptr = jds_matrix.iter_ptrs;
    for (auto [row_size, _] : jds_nnz_per_row) {
        for (int i = 0; i < row_size; i++) {
            jds_iters_ptr[i]++;
        }
    }
    std::exclusive_scan(jds_iters_ptr.begin(), jds_iters_ptr.end(), jds_iters_ptr.begin(), 0);
    // Bin the nonzeros
    std::vector<int> nnz_per_row_tmp(num_rows, 0);
    for (auto v : indices_tmp) {
        auto [row, col, value]      = v;
        auto new_row                = jds_reverse_permutation[row];
        auto nnz_idx                = jds_iters_ptr[nnz_per_row_tmp[new_row]++] + new_row;
        jds_matrix.columns[nnz_idx] = col;
        jds_matrix.values[nnz_idx]  = value;
    }
    return jds_matrix;
}
