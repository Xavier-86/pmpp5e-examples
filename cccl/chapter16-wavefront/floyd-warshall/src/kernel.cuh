// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "mdspan_utils.hpp" // mdspan_2D_out

#include <cuda/cmath>      // cuda::ceil_div
#include <cuda/numeric>    // cuda::add_overflow
#include <cuda/std/limits> // cuda::std::numeric_limits

//=================================================================================================
// Floyd-Warshall All-Pairs Shortest Path Algorithm
//
// The algorithm computes shortest paths between all pairs of vertices in a weighted graph.
// It works by iteratively considering each vertex k as an intermediate node.
//
// Recurrence relation:
//   distance_matrix[i][j] = min(distance_matrix[i][j], distance_matrix[i][k] +
//                               distance_matrix[k][j])
//
// The algorithm exhibits a wavefront pattern because iteration k depends on iteration k-1.
// Within each iteration k, all (i,j) pairs can be computed independently (parallelism).
//
// GPU Parallelization Strategy:
// - Outer loop (k iterations) runs sequentially on host (wavefront synchronization)
// - Inner loops (i,j pairs) are parallelized across GPU threads
// - Each thread block processes one row, threads process columns (coalesced memory access)
//=================================================================================================

using dist_t                     = int;

inline constexpr dist_t Infinity = cuda::std::numeric_limits<dist_t>::max();

//=================================================================================================
// CPU Floyd-Warshall baseline

void floyd_warshall_cpu(mdspan_2D_out<dist_t> distance_matrix) {
    auto num_vertices = distance_matrix.extent(0);
    for (size_t k = 0; k < num_vertices; ++k) {
        for (size_t i = 0; i < num_vertices; ++i) {
            auto dist_ik = distance_matrix(i, k); // distance_matrix[i][k]
            if (dist_ik == Infinity) {
                continue; // Early exit: no path from i to k
            }

            for (size_t j = 0; j < num_vertices; ++j) {
                auto dist_kj = distance_matrix(k, j); // distance_matrix[k][j]
                if (dist_kj == Infinity) {
                    continue; // Early exit: no path from k to j
                }

                auto [new_dist, overflow] = cuda::add_overflow(dist_ik, dist_kj);
                if (overflow) {
                    continue;
                }
                distance_matrix(i, j) = cuda::std::min(new_dist, distance_matrix(i, j));
            }
        }
    }
}

//=================================================================================================
// GPU Floyd-Warshall kernel

inline constexpr int FW_BlockDim = 128;

// Grid: (ceil(num_vertices/BlockDim), num_vertices) - one row per block in y-dimension
// Block: BlockDim threads process columns in x-dimension (coalesced access)
__global__
void floyd_warshall_kernel(mdspan_2D_out<dist_t> distance_matrix, int k) {
    int  i            = blockIdx.y; // Row index (one row per block in y-dimension)
    int  j            = blockIdx.x * blockDim.x + threadIdx.x; // Column index
    auto num_vertices = distance_matrix.extent(0);
    if (j >= num_vertices) {
        return;
    }
    // distance_matrix[i, k] does not need to be stored in shared memory thanks to L1 cache.
    // This simplifies the kernel and improves performance.
    auto dist_ik = distance_matrix(i, k);
    if (dist_ik == Infinity) {
        return; // Early exit: no path from i to k
    }

    auto dist_kj = distance_matrix(k, j);
    if (dist_kj == Infinity) {
        return; // Early exit: no path from k to j
    }
    // Update shortest path:
    // distance_matrix[i][j] = min(distance_matrix[i][j], distance_matrix[i][k] +
    //                             distance_matrix[k][j])
    auto [new_dist, overflow] = cuda::add_overflow(dist_ik, dist_kj);
    if (overflow) {
        return;
    }
    distance_matrix(i, j) = cuda::std::min(new_dist, distance_matrix(i, j));
}

// Host function: iterates over k (wavefront synchronization) and launches kernel for each k
void floyd_warshall_gpu(mdspan_2D_out<dist_t> d_dist) {
    auto num_vertices = d_dist.extent(0);
    dim3 grid_dim(cuda::ceil_div(num_vertices, FW_BlockDim), num_vertices);

    for (int k = 0; k < num_vertices; ++k) {
        floyd_warshall_kernel<<<grid_dim, FW_BlockDim>>>(d_dist, k);
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}
