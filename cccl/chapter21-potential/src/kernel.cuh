// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "mdspan_utils.hpp" // mdspan_3D
#include "span_utils.hpp"   // span_in

#include <cuda/atomic>    // cuda::atomic_ref
#include <cuda/cmath>     // cuda::ceil_div
#include <cuda/std/cmath> // cuda::std::sqrt

using energy_grid_t = mdspan_3D_out<float>;

inline void potential_atom_centric_cpu(span_in<const float> Q,
                                       span_in<const float> X,
                                       span_in<const float> Y,
                                       span_in<const float> Z,
                                       energy_grid_t        energy_grid) {
    int num_atoms  = Q.size();
    int num_points = energy_grid.extent(0);
    for (int atom = 0; atom < num_atoms; ++atom) {
        auto q = Q[atom];
        auto x = X[atom];
        auto y = Y[atom];
        auto z = Z[atom];
        for (int i = 0; i < num_points; ++i) {
            auto dz  = z - i;
            auto dz2 = dz * dz;
            for (int j = 0; j < num_points; ++j) {
                auto dy     = y - j;
                auto dy2    = dy * dy;
                auto dy2dz2 = dz2 + dy2;
                for (int k = 0; k < num_points; ++k) {
                    auto dx               = x - k;
                    energy_grid(i, j, k) += q / cuda::std::sqrt(dx * dx + dy2dz2);
                }
            }
        }
    }
}

inline void potential_grid_centric_cpu(span_in<const float> Q,
                                       span_in<const float> X,
                                       span_in<const float> Y,
                                       span_in<const float> Z,
                                       energy_grid_t        energy_grid) {
    int num_atoms  = Q.size();
    int num_points = energy_grid.extent(0);
    for (int i = 0; i < num_points; ++i) {
        for (int j = 0; j < num_points; ++j) {
            for (int k = 0; k < num_points; ++k) {
                for (int atom = 0; atom < num_atoms; ++atom) {
                    auto q                = Q[atom];
                    auto x                = X[atom];
                    auto y                = Y[atom];
                    auto z                = Z[atom];
                    auto dx               = x - k;
                    auto dy               = y - j;
                    auto dz               = z - i;
                    energy_grid(i, j, k) += q / cuda::std::sqrt(dx * dx + dy * dy + dz * dz);
                }
            }
        }
    }
}

//-------------------------------------------------------------------------------------------------
// kernels

__global__
void potential_atom_centric_kernel(span_in<const float> Q,
                                   span_in<const float> X,
                                   span_in<const float> Y,
                                   span_in<const float> Z,
                                   energy_grid_t        energy_grid) {
    using atomic_ref_t = cuda::atomic_ref<float, cuda::thread_scope_device>;
    int atom           = blockIdx.x * blockDim.x + threadIdx.x;
    int num_atoms      = Q.size();
    int num_points     = energy_grid.extent(0);
    if (atom < num_atoms) {
        auto q = Q[atom];
        auto x = X[atom];
        auto y = Y[atom];
        auto z = Z[atom];
        for (int i = 0; i < num_points; ++i) {
            auto dz  = z - i;
            auto dz2 = dz * dz;
            for (int j = 0; j < num_points; ++j) {
                auto dy     = y - j;
                auto dy2    = dy * dy;
                auto dy2dz2 = dz2 + dy2;
                for (int k = 0; k < num_points; ++k) {
                    auto dx              = x - k;
                    auto energy_grid_ref = atomic_ref_t{energy_grid(i, j, k)};
                    auto value           = q / cuda::std::sqrt(dx * dx + dy2dz2);
                    energy_grid_ref.fetch_add(value, cuda::memory_order_relaxed);
                }
            }
        }
    }
}

__global__
void potential_grid_centric_kernel(span_in<const float> Q,
                                   span_in<const float> X,
                                   span_in<const float> Y,
                                   span_in<const float> Z,
                                   energy_grid_t        energy_grid) {
    int i          = blockIdx.z * blockDim.z + threadIdx.z;
    int j          = blockIdx.y * blockDim.y + threadIdx.y;
    int k          = blockIdx.x * blockDim.x + threadIdx.x;
    int num_atoms  = Q.size();
    int num_points = energy_grid.extent(0);
    if (i < num_points && j < num_points && k < num_points) {
        for (int atom = 0; atom < num_atoms; ++atom) {
            auto q                = Q[atom];
            auto x                = X[atom];
            auto y                = Y[atom];
            auto z                = Z[atom];
            auto dx               = x - k;
            auto dy               = y - j;
            auto dz               = z - i;
            energy_grid(i, j, k) += q / cuda::std::sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
}

//-------------------------------------------------------------------------------------------------
// wrapper functions

inline void potential_atom_centric(span_in<const float> Q,
                                   span_in<const float> X,
                                   span_in<const float> Y,
                                   span_in<const float> Z,
                                   energy_grid_t        energy_grid) {
    constexpr int num_threads_per_block = 1024;
    int           num_atoms             = Q.size();
    auto          num_blocks            = cuda::ceil_div(num_atoms, num_threads_per_block);
    potential_atom_centric_kernel<<<num_blocks, num_threads_per_block>>>(Q, X, Y, Z, energy_grid);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

inline void potential_grid_centric(span_in<float> Q,
                                   span_in<float> X,
                                   span_in<float> Y,
                                   span_in<float> Z,
                                   energy_grid_t  energy_grid) {
    constexpr int num_threads_per_block = 8;
    int           num_points            = energy_grid.extent(0);
    auto          num_blocks            = cuda::ceil_div(num_points, num_threads_per_block);
    dim3          num_blocks_3(num_blocks, num_blocks, num_blocks);
    dim3          num_threads_per_block_3(num_threads_per_block, num_threads_per_block,
                                          num_threads_per_block);
    potential_grid_centric_kernel<<<num_blocks_3, num_threads_per_block_3>>>(Q, X, Y, Z,
                                                                             energy_grid);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}
