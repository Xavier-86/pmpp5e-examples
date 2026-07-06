// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "graph_common.hpp" // csr_graph_view_t
#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "span_utils.hpp"   // span_out

#include <cuda/atomic>            // cuda::atomic_ref
#include <cuda/cmath>             // cuda::ceil_div
#include <thrust/device_vector.h> // thrust::device_vector

//-------------------------------------------------------------------------------------------------
// BFS Frontier CPU

inline void bfs_frontier_cpu(csr_graph_view_t csr_graph,
                             int              src_vertex,
                             span_out<int>    level,
                             span_out<int>    prev_frontier,
                             span_out<int>    current_frontier) {
    level[src_vertex]      = 0;
    prev_frontier[0]       = src_vertex;
    int prev_frontier_size = 1;
    for (int current_level = 1; prev_frontier_size > 0; ++current_level) {
        // Visit vertices in the previous frontier
        int current_frontier_size = 0;
        for (int i = 0; i < prev_frontier_size; ++i) {
            auto vertex = prev_frontier[i];
            auto start  = csr_graph.src_offsets[vertex];
            auto end    = csr_graph.src_offsets[vertex + 1];
            for (auto edge = start; edge < end; ++edge) {
                auto neighbor = csr_graph.dst[edge];
                if (level[neighbor] == Unvisited) { // Vertex not previously visited
                    level[neighbor]                           = current_level;
                    current_frontier[current_frontier_size++] = neighbor;
                }
            }
        }
        cuda::std::swap(prev_frontier, current_frontier);
        prev_frontier_size = current_frontier_size;
    }
}

//-------------------------------------------------------------------------------------------------
// BFS Frontier Kernel

__global__
void bfs_frontier_kernel(csr_graph_view_t csr_graph,
                         span_out<int>    level,
                         int              current_level,
                         span_in<int>     prev_frontier,
                         span_out<int>    current_frontier,
                         span_out<int>    current_frontier_size) {
    using atomic_ref_t             = cuda::atomic_ref<int, cuda::thread_scope_device>;
    auto current_frontier_size_ref = atomic_ref_t{current_frontier_size[0]};
    int  i                         = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < prev_frontier.size()) {
        auto vertex = prev_frontier[i];
        auto start  = csr_graph.src_offsets[vertex];
        auto end    = csr_graph.src_offsets[vertex + 1];
        for (auto edge = start; edge < end; ++edge) {
            auto         neighbor = csr_graph.dst[edge];
            atomic_ref_t level_atomic_ref{level[neighbor]};
            auto         unvisited = Unvisited;
            if (level_atomic_ref.compare_exchange_strong(unvisited, current_level,
                                                         cuda::memory_order_relaxed,
                                                         cuda::memory_order_relaxed)) {
                auto idx = current_frontier_size_ref.fetch_add(1, cuda::memory_order_relaxed);
                current_frontier[idx] = neighbor;
            }
        }
    }
}

inline void bfs_frontier_gpu(csr_graph_view_t            d_csr_graph_view,
                             int                         src_vertex,
                             thrust::device_vector<int>& d_levels,
                             thrust::device_vector<int>& d_prev_frontier,
                             thrust::device_vector<int>& d_current_frontier,
                             thrust::device_vector<int>& d_current_frontier_size) {
    constexpr int num_threads_per_block = 128;
    d_levels[src_vertex]                = 0;
    d_prev_frontier[0]                  = src_vertex;
    int prev_frontier_size              = 1;
    for (int current_level = 1; prev_frontier_size > 0; ++current_level) {
        auto num_blocks            = cuda::ceil_div(prev_frontier_size, num_threads_per_block);
        d_current_frontier_size[0] = 0;
        bfs_frontier_kernel<<<num_blocks, num_threads_per_block>>>(
            d_csr_graph_view,                                        //
            to_span(d_levels),                                       //
            current_level,                                           //
            to_span(d_prev_frontier).subspan(0, prev_frontier_size), //
            to_span(d_current_frontier),                             //
            to_span(d_current_frontier_size));
        prev_frontier_size = d_current_frontier_size[0];
        cuda::std::swap(d_prev_frontier, d_current_frontier);
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

//-------------------------------------------------------------------------------------------------
// BFS Frontier Kernel with Privatized Frontier

inline constexpr int LocalFrontierCapacity = 1500;

__global__
void bfs_frontier_private_kernel(csr_graph_view_t csr_graph,
                                 span_out<int>    level,
                                 int              current_level,
                                 span_in<int>     prev_frontier,
                                 span_out<int>    current_frontier,
                                 span_out<int>    current_frontier_size) {
    using atomic_ref_t      = cuda::atomic_ref<int, cuda::thread_scope_device>;
    using atomic_ref_smem_t = cuda::atomic_ref<int, cuda::thread_scope_block>;
    // Initialize privatized frontier
    __shared__ cuda::std::array<int, LocalFrontierCapacity> current_frontier_smem;
    __shared__ int                                          local_frontier_size_smem;
    atomic_ref_t frontier_size_ref{current_frontier_size[0]};
    if (threadIdx.x == 0) {
        local_frontier_size_smem = 0;
    }
    __syncthreads();
    // Perform BFS
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < prev_frontier.size()) {
        auto vertex = prev_frontier[i];
        auto start  = csr_graph.src_offsets[vertex];
        auto end    = csr_graph.src_offsets[vertex + 1];
        for (auto edge = start; edge < end; ++edge) {
            auto         neighbor = csr_graph.dst[edge];
            atomic_ref_t level_atomic_ref{level[neighbor]};
            auto         unvisited = Unvisited;
            if (level_atomic_ref.compare_exchange_strong(unvisited, current_level,
                                                         cuda::memory_order_relaxed,
                                                         cuda::memory_order_relaxed)) {
                atomic_ref_smem_t ref{local_frontier_size_smem};
                auto local_frontier_size = ref.fetch_add(1, cuda::memory_order_relaxed);
                if (local_frontier_size < LocalFrontierCapacity) {
                    current_frontier_smem[local_frontier_size] = neighbor;
                }
                else {
                    auto idx = frontier_size_ref.fetch_add(1, cuda::memory_order_relaxed);
                    current_frontier[idx] = neighbor;
                }
            }
        }
    }
    __syncthreads();
    // Allocate in global frontier
    __shared__ int frontier_start_index;
    if (threadIdx.x == 0) {
        local_frontier_size_smem = ::min(local_frontier_size_smem, LocalFrontierCapacity);
        frontier_start_index     = frontier_size_ref.fetch_add(local_frontier_size_smem,
                                                               cuda::memory_order_relaxed);
    }
    __syncthreads();
    // Commit to global frontier
    for (int i = threadIdx.x; i < local_frontier_size_smem; i += blockDim.x) {
        auto frontier_index              = frontier_start_index + i;
        current_frontier[frontier_index] = current_frontier_smem[i];
    }
}

inline void bfs_frontier_private_gpu(csr_graph_view_t            d_csr_graph_view,
                                     int                         src_vertex,
                                     thrust::device_vector<int>& d_levels,
                                     thrust::device_vector<int>& d_prev_frontier,
                                     thrust::device_vector<int>& d_current_frontier,
                                     thrust::device_vector<int>& d_current_frontier_size) {
    constexpr int num_threads_per_block = 128;
    d_levels[src_vertex]                = 0;
    d_prev_frontier[0]                  = src_vertex;
    int prev_frontier_size              = 1;
    for (int current_level = 1; prev_frontier_size > 0; ++current_level) {
        auto num_blocks            = cuda::ceil_div(prev_frontier_size, num_threads_per_block);
        d_current_frontier_size[0] = 0;
        bfs_frontier_private_kernel<<<num_blocks, num_threads_per_block>>>(
            d_csr_graph_view,                                        //
            to_span(d_levels),                                       //
            current_level,                                           //
            to_span(d_prev_frontier).subspan(0, prev_frontier_size), //
            to_span(d_current_frontier),                             //
            to_span(d_current_frontier_size));
        prev_frontier_size = d_current_frontier_size[0];
        cuda::std::swap(d_prev_frontier, d_current_frontier);
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

//-------------------------------------------------------------------------------------------------
// BFS Frontier Kernel with block-level synchronization

inline constexpr int MaxBlockSize = 1024;

__global__
void bfs_block_sync_kernel(csr_graph_view_t csr_graph,
                           span_out<int>    level,
                           span_out<int>    current_level,
                           span_out<int>    buffer_prev_frontier,
                           int              prev_frontier_size,
                           span_out<int>    current_frontier,
                           span_out<int>    current_frontier_size) {
    using atomic_ref_t = cuda::atomic_ref<int, cuda::thread_scope_device>;
    int  i             = threadIdx.x;
    auto local_level   = current_level[0];
    auto prev_frontier = buffer_prev_frontier.subspan(0, prev_frontier_size);
    while (true) {
        if (threadIdx.x == 0) {
            current_frontier_size[0] = 0;
        }
        __syncthreads();
        if (i < prev_frontier.size()) {
            auto vertex = prev_frontier[i];
            auto start  = csr_graph.src_offsets[vertex];
            auto end    = csr_graph.src_offsets[vertex + 1];
            for (auto edge = start; edge < end; ++edge) {
                auto         neighbor = csr_graph.dst[edge];
                atomic_ref_t level_atomic_ref{level[neighbor]};
                auto         unvisited = Unvisited;
                if (level_atomic_ref.compare_exchange_strong(unvisited, local_level,
                                                             cuda::memory_order_relaxed,
                                                             cuda::memory_order_relaxed)) {
                    auto current_frontier_size_ref = atomic_ref_t{current_frontier_size[0]};
                    auto idx = current_frontier_size_ref.fetch_add(1, cuda::memory_order_relaxed);
                    current_frontier[idx] = neighbor;
                }
            }
        }
        __syncthreads();

        auto frontier_size = current_frontier_size[0];
        if (frontier_size > 0 && frontier_size <= MaxBlockSize) {
            ++local_level;
            cuda::std::swap(buffer_prev_frontier, current_frontier);
            prev_frontier = buffer_prev_frontier.subspan(0, frontier_size);
        }
        else {
            break;
        }
        __syncthreads();
    };
    if (threadIdx.x == 0) {
        current_level[0] = local_level;
    }
}

inline void bfs_block_sync_gpu(csr_graph_view_t            d_csr_graph_view,
                               int                         src_vertex,
                               thrust::device_vector<int>& d_levels,
                               thrust::device_vector<int>& d_prev_frontier,
                               thrust::device_vector<int>& d_current_frontier,
                               thrust::device_vector<int>& d_current_frontier_size) {
    constexpr int              num_threads_per_block = 128;
    thrust::device_vector<int> d_current_level(1, 0);
    d_levels[src_vertex]   = 0;
    d_prev_frontier[0]     = src_vertex;
    int prev_frontier_size = 1;
    for (int current_level = 1; prev_frontier_size > 0; ++current_level) {
        auto num_blocks            = cuda::ceil_div(prev_frontier_size, num_threads_per_block);
        d_current_frontier_size[0] = 0;

        if (prev_frontier_size >= MaxBlockSize) {
            bfs_frontier_kernel<<<num_blocks, num_threads_per_block>>>(
                d_csr_graph_view,                                        //
                to_span(d_levels),                                       //
                current_level,                                           //
                to_span(d_prev_frontier).subspan(0, prev_frontier_size), //
                to_span(d_current_frontier),                             //
                to_span(d_current_frontier_size));
            cuda::std::swap(d_prev_frontier, d_current_frontier);
        }
        else {
            auto old_level     = current_level;
            d_current_level[0] = current_level;
            bfs_block_sync_kernel<<<1, MaxBlockSize>>>(d_csr_graph_view,            //
                                                       to_span(d_levels),           //
                                                       to_span(d_current_level),    //
                                                       to_span(d_prev_frontier),    //
                                                       prev_frontier_size,          //
                                                       to_span(d_current_frontier), //
                                                       to_span(d_current_frontier_size));

            current_level = d_current_level[0];
            if ((current_level - old_level) % 2 == 0) {
                cuda::std::swap(d_prev_frontier, d_current_frontier);
            }
        }
        prev_frontier_size = d_current_frontier_size[0];
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

//-------------------------------------------------------------------------------------------------
// BFS Frontier Kernel with grid-level synchronization

#include <cooperative_groups.h>

using namespace cooperative_groups;

__global__
void bfs_grid_sync_kernel(csr_graph_view_t csr_graph,
                          span_out<int>    level,
                          span_out<int>    prev_frontier,
                          span_out<int>    current_frontier,
                          span_out<int>    current_frontier_size) {
    using atomic_ref_t      = cuda::atomic_ref<int, cuda::thread_scope_device>;
    using atomic_ref_smem_t = cuda::atomic_ref<int, cuda::thread_scope_block>;
    // Initialize privatized frontier
    __shared__ cuda::std::array<int, LocalFrontierCapacity> current_frontier_smem;
    __shared__ int                                          current_frontier_size_smem;
    atomic_ref_t frontier_size_ref{current_frontier_size[0]};

    auto grid               = this_grid();
    auto prev_frontier_size = 1;
    for (int current_level = 1; prev_frontier_size > 0; ++current_level) {
        if (threadIdx.x == 0) {
            current_frontier_size_smem = 0;
        }
        __syncthreads();
        // Perform BFS
        for (int i = grid.thread_rank(); i < prev_frontier_size; i += grid.num_threads()) {
            auto vertex = prev_frontier[i];
            auto start  = csr_graph.src_offsets[vertex];
            auto end    = csr_graph.src_offsets[vertex + 1];
            for (auto edge = start; edge < end; ++edge) {
                auto         neighbor = csr_graph.dst[edge];
                atomic_ref_t level_atomic_ref{level[neighbor]};
                auto         unvisited = Unvisited;
                if (level_atomic_ref.compare_exchange_strong(unvisited, current_level,
                                                             cuda::memory_order_relaxed,
                                                             cuda::memory_order_relaxed)) {
                    atomic_ref_smem_t ref{current_frontier_size_smem};
                    auto local_frontier_size = ref.fetch_add(1, cuda::memory_order_relaxed);
                    if (local_frontier_size < LocalFrontierCapacity) {
                        current_frontier_smem[local_frontier_size] = neighbor;
                    }
                    else {
                        auto idx = frontier_size_ref.fetch_add(1, cuda::memory_order_relaxed);
                        current_frontier[idx] = neighbor;
                    }
                }
            }
        }
        __syncthreads();
        // Allocate in global frontier
        __shared__ int frontier_start_index;
        if (threadIdx.x == 0) {
            current_frontier_size_smem = ::min(current_frontier_size_smem, LocalFrontierCapacity);
            frontier_start_index       = frontier_size_ref.fetch_add(current_frontier_size_smem,
                                                                     cuda::memory_order_relaxed);
        }
        __syncthreads();
        // Commit to global frontier
        for (int i = threadIdx.x; i < current_frontier_size_smem; i += blockDim.x) {
            auto frontier_index              = frontier_start_index + i;
            current_frontier[frontier_index] = current_frontier_smem[i];
        }
        grid.sync();
        prev_frontier_size = current_frontier_size[0];
        grid.sync();
        if (grid.thread_rank() == 0) {
            current_frontier_size[0] = 0;
        }
        grid.sync();
        // Swap buffers
        cuda::std::swap(prev_frontier, current_frontier);
    }
}

inline void bfs_grid_sync_gpu(csr_graph_view_t            d_csr_graph_view,
                              int                         src_vertex,
                              int                         multi_processor_count,
                              thrust::device_vector<int>& d_levels,
                              thrust::device_vector<int>& d_prev_frontier,
                              thrust::device_vector<int>& d_current_frontier,
                              thrust::device_vector<int>& d_current_frontier_size) {
    constexpr int num_threads_per_block = 256;
    // compute the maximum number of blocks per SM
    int num_block_per_sm = 0;
    CHECK_CUDA_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &num_block_per_sm, bfs_grid_sync_kernel, num_threads_per_block, 0));
    // compute the kernel number of blocks
    auto num_blocks = multi_processor_count * num_block_per_sm;
    // arguments initialization
    d_levels[src_vertex]       = 0;
    d_prev_frontier[0]         = src_vertex;
    d_current_frontier_size[0] = 0;
    // set the kernel arguments
    auto  d_level_arg                 = to_span(d_levels);
    auto  d_prev_frontier_arg         = to_span(d_prev_frontier);
    auto  d_current_frontier_arg      = to_span(d_current_frontier);
    auto  d_current_frontier_size_arg = to_span(d_current_frontier_size);
    void* kernel_args[]               = {static_cast<void*>(&d_csr_graph_view),       //
                                         static_cast<void*>(&d_level_arg),            //
                                         static_cast<void*>(&d_prev_frontier_arg),    //
                                         static_cast<void*>(&d_current_frontier_arg), //
                                         static_cast<void*>(&d_current_frontier_size_arg)};
    // launch the kernel
    CHECK_CUDA_ERROR(cudaLaunchCooperativeKernel(bfs_grid_sync_kernel, num_blocks,
                                                 num_threads_per_block, kernel_args));
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
}
