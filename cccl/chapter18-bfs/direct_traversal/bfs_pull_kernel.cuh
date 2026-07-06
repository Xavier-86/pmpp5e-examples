// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "graph_common.hpp" // Unvisited
#include "host_utils.hpp"   // CHECK_CUDA_ERROR
#include "span_utils.hpp"   // span_out

#include <cuda/cmath>             // cuda::ceil_div
#include <thrust/device_vector.h> // thrust::device_vector

template <typename idx_t>
struct CSCGraphView {
    int                    num_vertices, num_edges;
    cuda::std::span<idx_t> dst_offsets;
    cuda::std::span<idx_t> src;
};

using csc_graph_view_t = CSCGraphView<int>;

//-------------------------------------------------------------------------------------------------
// Pull Kernel

inline void bfs_pull_cpu(csc_graph_view_t csc_graph, int src_vertex, span_out<int> level) {
    level[src_vertex]       = 0;
    bool new_vertex_visited = true;
    for (int current_level = 1; new_vertex_visited; ++current_level) {
        new_vertex_visited = false;
        for (int vertex = 0; vertex < csc_graph.num_vertices; ++vertex) {
            if (level[vertex] == Unvisited) { // Vertex not previously visited
                auto start = csc_graph.dst_offsets[vertex];
                auto end   = csc_graph.dst_offsets[vertex + 1];
                for (auto edge = start; edge < end; ++edge) {
                    auto neighbor = csc_graph.src[edge];
                    if (level[neighbor] == current_level - 1) {
                        level[vertex]      = current_level;
                        new_vertex_visited = true;
                        break;
                    }
                }
            }
        }
    }
}

__global__
void bfs_pull_kernel(csc_graph_view_t csc_graph,
                     span_out<int>    level,
                     span_out<bool>   new_vertex_visited,
                     int              current_level) {
    int vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex < csc_graph.num_vertices) {
        if (level[vertex] == Unvisited) { // Vertex not previously visited
            auto start = csc_graph.dst_offsets[vertex];
            auto end   = csc_graph.dst_offsets[vertex + 1];
            for (auto edge = start; edge < end; ++edge) {
                auto neighbor = csc_graph.src[edge];
                if (level[neighbor] == current_level - 1) {
                    level[vertex]         = current_level;
                    new_vertex_visited[0] = true;
                    break;
                }
            }
        }
    }
}

inline int bfs_pull_gpu(csc_graph_view_t             d_csc_graph_view,
                        int                          src_vertex,
                        thrust::device_vector<bool>& d_new_vertex_visited,
                        thrust::device_vector<int>&  d_levels) {
    constexpr int num_threads_per_block = 128;
    auto          num_vertices          = d_csc_graph_view.num_vertices;
    auto          num_blocks            = cuda::ceil_div(num_vertices, num_threads_per_block);
    d_levels[src_vertex]                = 0;
    bool new_vertex_visited             = true;
    int  current_level                  = 1;
    for (; new_vertex_visited; ++current_level) {
        d_new_vertex_visited[0] = false;
        bfs_pull_kernel<<<num_blocks, num_threads_per_block>>>(
            d_csc_graph_view, to_span(d_levels), to_span(d_new_vertex_visited), current_level);
        new_vertex_visited = d_new_vertex_visited[0];
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
    return current_level - 1;
}
