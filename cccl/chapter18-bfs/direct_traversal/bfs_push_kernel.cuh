// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "graph_common.hpp" // csr_graph_view_t
#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "span_utils.hpp"   // span_out

#include <cuda/cmath>             // cuda::ceil_div
#include <thrust/device_vector.h> // thrust::device_vector

//-------------------------------------------------------------------------------------------------
// Push Kernel

inline void bfs_push_cpu(csr_graph_view_t csr_graph, int src_vertex, span_out<int> level) {
    level[src_vertex]       = 0;
    bool new_vertex_visited = true;
    for (int current_level = 1; new_vertex_visited; ++current_level) {
        new_vertex_visited = false;
        for (int vertex = 0; vertex < csr_graph.num_vertices; ++vertex) {
            if (level[vertex] == current_level - 1) {
                auto start = csr_graph.src_offsets[vertex];
                auto end   = csr_graph.src_offsets[vertex + 1];
                for (auto edge = start; edge < end; ++edge) {
                    auto neighbor = csr_graph.dst[edge];
                    if (level[neighbor] == Unvisited) { // Vertex not previously visited
                        level[neighbor]    = current_level;
                        new_vertex_visited = true;
                    }
                }
            }
        }
    }
}

__global__
void bfs_push_kernel(csr_graph_view_t      csr_graph,
                     cuda::std::span<int>  level,
                     cuda::std::span<bool> new_vertex_visited,
                     int                   current_level) {
    int vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex < csr_graph.num_vertices) {
        if (level[vertex] == current_level - 1) {
            auto start = csr_graph.src_offsets[vertex];
            auto end   = csr_graph.src_offsets[vertex + 1];
            for (auto edge = start; edge < end; ++edge) {
                auto neighbor = csr_graph.dst[edge];
                if (level[neighbor] == Unvisited) { // Vertex not previously visited
                    // set the level of the neighbor to the current level
                    // the race condition is benign because all updates are done with the same value
                    level[neighbor]       = current_level;
                    new_vertex_visited[0] = true;
                }
            }
        }
    }
}

inline int bfs_push_gpu(csr_graph_view_t             d_csr_graph_view,
                        int                          src_vertex,
                        thrust::device_vector<bool>& d_new_vertex_visited,
                        thrust::device_vector<int>&  d_levels) {
    constexpr int num_threads_per_block = 128;
    auto          num_vertices          = d_csr_graph_view.num_vertices;
    auto          num_blocks            = cuda::ceil_div(num_vertices, num_threads_per_block);
    d_levels[src_vertex]                = 0;
    bool new_vertex_visited             = true;
    int  current_level                  = 1;
    for (; new_vertex_visited; ++current_level) {
        d_new_vertex_visited[0] = false;
        bfs_push_kernel<<<num_blocks, num_threads_per_block>>>(
            d_csr_graph_view, to_span(d_levels), to_span(d_new_vertex_visited), current_level);
        new_vertex_visited = d_new_vertex_visited[0];
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
    return current_level - 1;
}
