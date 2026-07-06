// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "mdspan_utils.hpp" // mdspan_2D_out
#include "span_utils.hpp"   // span_in, span_out

#include <cuda/cmath>       // cuda::ceil_div
#include <cuda/std/cstdint> // uint8_t

//=================================================================================================
// Smith-Waterman Local Sequence Alignment Algorithm
//
// The algorithm finds the optimal local alignment between two sequences by computing a scoring
// matrix where each cell sw_scoring_matrix[r][q] represents the best alignment score ending at
// position (r,q) in the query and reference sequences.
//
// Recurrence relation:
//   sw_scoring_matrix[r][q] =
//      max(0,                                      // Reset (local alignment can start anywhere)
//          sw_scoring_matrix[r-1][q-1] + score,                 // Diagonal: match/mismatch
//          (substitution) sw_scoring_matrix[r][q-1] + deletion, // West: gap in query
//          (deletion) sw_scoring_matrix[r-1][q] + insertion)    // North: gap in
//          reference (insertion)
//
// Data dependencies form an antidiagonal wavefront pattern:
//
//        q=0  q=1  q=2  q=3  q=4
//   r=0   0    0    0    0    0      Each cell depends on three neighbors:
//   r=1   0   d=2  d=3  d=4  d=5       - North (N):      sw_scoring_matrix[r-1][q]
//   r=2   0   d=3  d=4  d=5  d=6       - West (W):       sw_scoring_matrix[r][q-1]
//   r=3   0   d=4  d=5  d=6  d=7       - NorthWest (NW): sw_scoring_matrix[r-1][q-1]
//   r=4   0   d=5  d=6  d=7  d=8
//
// Cells on the same antidiagonal d = r + q can be computed in parallel.
//
// GPU Parallelization Strategies:
// 1. Basic:  One thread per cell on each antidiagonal (fine-grained parallelism)
// 2. Square: Process square tiles along tile antidiagonals (improved data reuse)
// 3. Hyper:  Process parallelogram tiles with shearing (better parallelism, bank-conflict-free)
//=================================================================================================

// Scoring parameters
inline constexpr int SW_Match     = 3;
inline constexpr int SW_Mismatch  = -3;
inline constexpr int SW_Insertion = -2;
inline constexpr int SW_Deletion  = -2;

using seq_t                       = uint8_t;
using score_t                     = int;

// Compute Smith-Waterman recurrence for a single cell
__host__ __device__ __forceinline__
score_t  sw_recurrence(score_t north, score_t west, score_t north_west, bool is_match) {
    auto substitution = is_match ? SW_Match : SW_Mismatch;
    return cuda::std::max(
        {score_t{0}, north_west + substitution, west + SW_Deletion, north + SW_Insertion});
}

//=================================================================================================
// CPU Smith-Waterman baseline

inline void smith_waterman_cpu(span_in<seq_t>     query,
                               span_in<seq_t>     reference,
                               mdspan_2D_out<int> sw_scoring_matrix) {
    auto length = sw_scoring_matrix.extent(0);
    for (size_t r = 1; r < length; ++r) {
        for (size_t q = 1; q < length; ++q) {
            auto north              = sw_scoring_matrix(r - 1, q);
            auto west               = sw_scoring_matrix(r, q - 1);
            auto north_west         = sw_scoring_matrix(r - 1, q - 1);
            bool is_match           = (query[r - 1] == reference[q - 1]);
            sw_scoring_matrix(r, q) = sw_recurrence(north, west, north_west, is_match);
        }
    }
}

//=================================================================================================
// Basic GPU kernel: Antidiagonal parallelization
//
// Each kernel launch processes one antidiagonal. Threads are assigned to cells along
// the antidiagonal. Simple but has low data reuse and high kernel launch overhead.
inline constexpr int SW_BlockDim = 64;

__global__
void smith_waterman_basic_kernel(span_in<seq_t>         query,
                                 span_in<seq_t>         reference,
                                 mdspan_2D_out<score_t> sw_scoring_matrix,
                                 int                    diag) {
    int  tid    = blockIdx.x * blockDim.x + threadIdx.x;
    auto length = sw_scoring_matrix.extent(0);
    // Map thread to (r, q) coordinates on the antidiagonal
    // For diag < length: q starts at 1 and increases
    // For diag >= length: q starts at (diag - length + 2) due to boundary
    auto q = (diag < length) ? (tid + 1) : (diag - (length - 1) + tid);
    auto r = diag - q;

    if (q >= 1 && q < length && r >= 1 && r < length) {
        auto north              = sw_scoring_matrix(r - 1, q);
        auto west               = sw_scoring_matrix(r, q - 1);
        auto north_west         = sw_scoring_matrix(r - 1, q - 1);
        bool is_match           = (query[r - 1] == reference[q - 1]);
        sw_scoring_matrix(r, q) = sw_recurrence(north, west, north_west, is_match);
    }
}

inline void smith_waterman_basic_gpu(span_in<seq_t>         d_query,
                                     span_in<seq_t>         d_reference,
                                     mdspan_2D_out<score_t> d_sw_scoring_matrix) {
    // Process antidiagonals from d=2 (first cell [1,1]) to d=2*length-2 (last cell)
    auto length = d_sw_scoring_matrix.extent(0);
    for (int diag = 2; diag < 2 * length - 1; ++diag) {
        // Number of cells on this antidiagonal
        int num_threads = (diag < length) ? (diag - 1) : (2 * length - 1 - diag);
        int num_blocks  = cuda::ceil_div(num_threads, SW_BlockDim);
        smith_waterman_basic_kernel<<<num_blocks, SW_BlockDim>>>(d_query, d_reference,
                                                                 d_sw_scoring_matrix, diag);
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

//=================================================================================================
// Square tiling GPU kernel
//
// Tiles the scoring matrix into square blocks processed along tile antidiagonals.
// Within each tile, antidiagonals are computed sequentially in shared memory.
// Improves data reuse compared to basic kernel.
//
//   Tile antidiagonals:     Within a tile (antidiagonals):
//   +---+---+---+            +---+---+---+---+
//   | 0 | 1 | 2 |            | 0 | 1 | 2 | 3 |
//   +---+---+---+            +---+---+---+---+
//   | 1 | 2 | 3 |            | 1 | 2 | 3 | 4 |  <- Each thread processes
//   +---+---+---+            +---+---+---+---+     one row in the tile
//   | 2 | 3 | 4 |            | 2 | 3 | 4 | 5 |
//   +---+---+---+            +---+---+---+---+
//                            | 3 | 4 | 5 | 6 |
//                            +---+---+---+---+

// Load north neighbor: from global memory if at tile top edge, else from shared memory
__device__ __forceinline__
score_t load_north_square(mdspan_2D_in<score_t> sw_scoring_matrix,
                          int                   r,
                          int                   q,
                          mdspan_2D_in<score_t> smem_tile,
                          int                   r_tile,
                          int                   q_tile) {
    return (r_tile == 0) ? sw_scoring_matrix(r - 1, q) : smem_tile(r_tile - 1, q_tile);
}

// Load west neighbor: from global memory if at tile left edge, else from shared memory
__device__ __forceinline__
score_t load_west_square(mdspan_2D_in<score_t> sw_scoring_matrix,
                         int                   r,
                         int                   q,
                         mdspan_2D_in<score_t> smem_tile,
                         int                   r_tile,
                         int                   q_tile) {
    return (q_tile == 0) ? sw_scoring_matrix(r, q - 1) : smem_tile(r_tile, q_tile - 1);
}

// Load northwest neighbor: from global memory if at tile top/left edge, else from shared memory
__device__ __forceinline__
score_t load_northwest_square(mdspan_2D_in<score_t> sw_scoring_matrix,
                              int                   r,
                              int                   q,
                              mdspan_2D_in<score_t> smem_tile,
                              int                   r_tile,
                              int                   q_tile) {
    return (r_tile == 0 || q_tile == 0) ? sw_scoring_matrix(r - 1, q - 1)
                                        : smem_tile(r_tile - 1, q_tile - 1);
}

// Store completed tile to global memory with coalesced writes
__device__ __forceinline__
void store_tile_square(mdspan_2D_out<score_t> sw_scoring_matrix,
                       mdspan_2D_in<score_t>  smem_tile,
                       int                    tile_row,
                       int                    tile_col) {
    auto length = sw_scoring_matrix.extent(0);
    for (int row = 0; row < SW_BlockDim; ++row) {
        int r = SW_BlockDim * tile_row + row + 1;
        int q = SW_BlockDim * tile_col + threadIdx.x + 1;
        if (r < length && q < length) {
            sw_scoring_matrix(r, q) = smem_tile(row, threadIdx.x);
        }
    }
}

__global__
void smith_waterman_square_kernel(span_in<seq_t>         query,
                                  span_in<seq_t>         reference,
                                  int                    tile_diag,
                                  mdspan_2D_out<score_t> sw_scoring_matrix) {
    __shared__ score_t tile[SW_BlockDim][SW_BlockDim];
    constexpr int      tile_width  = SW_BlockDim;
    auto               length      = sw_scoring_matrix.extent(0);
    auto               num_tiles_x = cuda::ceil_div(length - 1, tile_width);
    auto               smem_tile   = to_mdspan(tile);
    // Map block to tile coordinates on the tile antidiagonal
    int tile_row = blockIdx.x;
    int tile_col = tile_diag - blockIdx.x;
    int r_tile   = threadIdx.x;                        // Thread's row in tile
    int r        = tile_width * tile_row + r_tile + 1; // Global row

    if (tile_col >= 0 && tile_col < num_tiles_x) {
        // Process antidiagonals within the tile (2*tile_width-1 antidiagonals total)
        for (int d_tile = 0; d_tile < 2 * tile_width - 1; ++d_tile) {
            int q_tile = d_tile - threadIdx.x;               // Column in tile
            int q      = tile_width * tile_col + q_tile + 1; // Global column

            if (q_tile >= 0 && q_tile < tile_width && r < length && q < length) {
                auto north = load_north_square(sw_scoring_matrix, r, q, smem_tile, r_tile, q_tile);
                auto west  = load_west_square(sw_scoring_matrix, r, q, smem_tile, r_tile, q_tile);
                auto north_west = load_northwest_square(sw_scoring_matrix, r, q, smem_tile, r_tile,
                                                        q_tile);
                bool is_match   = (query[r - 1] == reference[q - 1]);
                smem_tile(r_tile, q_tile) = sw_recurrence(north, west, north_west, is_match);
            }
            __syncthreads();
        }
        store_tile_square(sw_scoring_matrix, smem_tile, tile_row, tile_col);
    }
}

inline void smith_waterman_square_gpu(span_in<seq_t>         d_query,
                                      span_in<seq_t>         d_reference,
                                      mdspan_2D_out<score_t> d_sw_scoring_matrix) {
    auto length    = d_sw_scoring_matrix.extent(0);
    int  num_tiles = cuda::ceil_div(length - 1, SW_BlockDim);
    for (int tile_diag = 0; tile_diag < 2 * num_tiles - 1; ++tile_diag) {
        smith_waterman_square_kernel<<<num_tiles, SW_BlockDim>>>(d_query, d_reference, tile_diag,
                                                                 d_sw_scoring_matrix);
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

//=================================================================================================
// Hyper tiling GPU kernel (parallelogram tiles)
//
// Uses sheared (parallelogram) tiles instead of square tiles. Key advantages:
// 1. Threads within a tile can process columns in parallel (no intra-tile wavefront)
// 2. Bank-conflict-free shared memory access via padding
// 3. Fewer kernel launches (3*num_tiles-1 vs 2*num_tiles-1 for same work)
//
// The shearing transforms the coordinate system:
//   transformed_q = q + ShearFactor * r  (with ShearFactor = -1)
//
// This allows all threads to work on the same tile column simultaneously.

inline constexpr int ShearFactor = -1;

using mdspan_tile_t              = cuda::std::mdspan<score_t,
                                                     cuda::std::extents<int, SW_BlockDim, SW_BlockDim>, //
                                                     cuda::std::layout_stride>;

__device__ __forceinline__
void initialize_tile_hyper(mdspan_tile_t tile) {
    const auto tile_width = tile.extent(0);
    for (int row = 0; row < tile_width; ++row) {
        tile(row, threadIdx.x) = score_t{0};
    }
    __syncthreads();
}

// Apply affine transformation for parallelogram tiling
__device__ __forceinline__
int shear_transform(int x, int y) { return x + ShearFactor * y; }

__device__ __forceinline__
score_t load_north_hyper(mdspan_2D_in<score_t> sw_scoring_matrix,
                         int                   r,
                         int                   q,
                         mdspan_tile_t         smem_tile,
                         int                   r_tile,
                         int                   q_tile) {
    // North neighbor in transformed coordinates has offset ShearFactor in q_tile
    return (r_tile == 0 || q_tile == 0) ? sw_scoring_matrix(r - 1, q)
                                        : smem_tile(r_tile - 1, q_tile + ShearFactor);
}

__device__ __forceinline__
score_t load_west_hyper(mdspan_2D_in<score_t> sw_scoring_matrix,
                        int                   r,
                        int                   q,
                        mdspan_tile_t         smem_tile,
                        int                   r_tile,
                        int                   q_tile) {
    return (q_tile == 0) ? sw_scoring_matrix(r, q - 1) : smem_tile(r_tile, q_tile - 1);
}

__device__ __forceinline__
score_t load_northwest_hyper(mdspan_2D_in<score_t> sw_scoring_matrix,
                             int                   r,
                             int                   q,
                             mdspan_tile_t         smem_tile,
                             int                   r_tile,
                             int                   q_tile) {
    // Northwest in transformed coordinates: combines both transformations
    return (r_tile == 0 || q_tile == 0 || q_tile == 1)
               ? sw_scoring_matrix(r - 1, q - 1)
               : smem_tile(r_tile - 1, q_tile - 1 + ShearFactor);
}

__device__ __forceinline__
void store_tile_hyper(mdspan_2D_out<score_t> sw_scoring_matrix,
                      mdspan_tile_t          smem_tile,
                      int                    tile_row,
                      int                    tile_col) {
    const auto length     = sw_scoring_matrix.extent(0);
    const auto tile_width = smem_tile.extent(0);
    for (int row = 0; row < tile_width; ++row) {
        int r = tile_width * tile_row + row + 1;
        int q = tile_width * tile_col + shear_transform(threadIdx.x, row) + 1;
        if (r < length && q < length) {
            sw_scoring_matrix(r, q) = smem_tile(row, threadIdx.x);
        }
    }
}

__global__
void smith_waterman_hyper_kernel(span_in<seq_t>         query,
                                 span_in<seq_t>         reference,
                                 int                    tile_diag,
                                 mdspan_2D_out<score_t> sw_scoring_matrix) {
    // NOTE: sizeof(score_t) = 4 bytes, shared memory bank is 4 bytes, so Padding = 1
    constexpr int      Padding = 1;
    __shared__ score_t tile[SW_BlockDim][SW_BlockDim + Padding];
    constexpr int      tile_width  = SW_BlockDim;
    const int          length      = sw_scoring_matrix.extent(0);
    const int          num_tiles_x = cuda::ceil_div(length - 1, tile_width);
    auto               smem_tile   = to_padded_mdspan<Padding>(tile);

    // Parallelogram tiling: tile_col offset by 2*tile_row due to shearing
    int tile_row = blockIdx.x;
    int tile_col = tile_diag - blockIdx.x * 2;
    int r_tile   = threadIdx.x;
    int r        = tile_width * tile_row + r_tile + 1;

    if (tile_col >= 0 && tile_col <= num_tiles_x) {
        initialize_tile_hyper(smem_tile);

        // Only tile_width iterations needed (vs 2*tile_width-1 for square tiles)
        for (int d_tile = 0; d_tile < tile_width; ++d_tile) {
            int q_tile = d_tile;
            int q      = tile_width * tile_col + shear_transform(q_tile, r_tile) + 1;

            if (r < length && q >= 1 && q < length) {
                auto north = load_north_hyper(sw_scoring_matrix, r, q, smem_tile, r_tile, q_tile);
                auto west  = load_west_hyper(sw_scoring_matrix, r, q, smem_tile, r_tile, q_tile);
                auto north_west = load_northwest_hyper(sw_scoring_matrix, r, q, smem_tile, r_tile,
                                                       q_tile);
                bool is_match   = (query[r - 1] == reference[q - 1]);
                smem_tile(r_tile, q_tile) = sw_recurrence(north, west, north_west, is_match);
            }
            __syncthreads();
        }
        store_tile_hyper(sw_scoring_matrix, smem_tile, tile_row, tile_col);
    }
}
void smith_waterman_hyper_gpu(span_in<seq_t>         d_query,
                              span_in<seq_t>         d_reference,
                              mdspan_2D_out<score_t> d_sw_scoring_matrix) {
    auto length    = d_sw_scoring_matrix.extent(0);
    auto num_tiles = cuda::ceil_div(length - 1, SW_BlockDim);
    // 3*num_tiles-1 tile antidiagonals due to parallelogram shape
    for (int tile_diag = 0; tile_diag < 3 * num_tiles - 1; ++tile_diag) {
        smith_waterman_hyper_kernel<<<num_tiles, SW_BlockDim>>>(d_query, d_reference, tile_diag,
                                                                d_sw_scoring_matrix);
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}
