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
struct COOGraphView {
    int                    num_vertices, num_edges;
    cuda::std::span<idx_t> dst;
    cuda::std::span<idx_t> src;
};

using coo_graph_view_t = COOGraphView<int>;

//-------------------------------------------------------------------------------------------------
// BFS edge centric cpu

inline void bfs_edge_centric_cpu(coo_graph_view_t coo_graph, int src_vertex, span_out<int> level) {
    level[src_vertex]       = 0;
    bool new_vertex_visited = true;
    for (int current_level = 1; new_vertex_visited; ++current_level) {
        new_vertex_visited = false;
        for (int edge = 0; edge < coo_graph.num_edges; ++edge) {
            auto vertex   = coo_graph.src[edge];
            auto neighbor = coo_graph.dst[edge];
            if (level[vertex] == current_level - 1) {
                if (level[neighbor] == Unvisited) { // Vertex not previously visited
                    level[neighbor]    = current_level;
                    new_vertex_visited = true;
                }
            }
        }
    }
}

//-------------------------------------------------------------------------------------------------
// BFS edge centric kernel

__global__
void bfs_edge_centric_kernel(coo_graph_view_t coo_graph,
                             span_out<int>    level,
                             span_out<bool>   new_vertex_visited,
                             int              current_level) {
    int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge < coo_graph.num_edges) {
        auto vertex   = coo_graph.src[edge];
        auto neighbor = coo_graph.dst[edge];
        if (level[vertex] == current_level - 1) {
            if (level[neighbor] == Unvisited) { // Vertex not previously visited
                // set the level of the neighbor to the current level
                // the race condition is benign because all updates are done with the same value
                level[neighbor]       = current_level;
                new_vertex_visited[0] = true;
            }
        }
    }
}

inline int bfs_edge_centric_gpu(coo_graph_view_t             d_coo_graph_view,
                                int                          src_vertex,
                                thrust::device_vector<bool>& d_new_vertex_visited,
                                thrust::device_vector<int>&  d_levels) {
    constexpr int num_threads_per_block = 128;
    auto          num_edges             = d_coo_graph_view.num_edges;
    auto          num_blocks            = cuda::ceil_div(num_edges, num_threads_per_block);
    d_levels[src_vertex]                = 0;
    bool new_vertex_visited             = true;
    int  current_level                  = 1;
    for (; new_vertex_visited; ++current_level) {
        d_new_vertex_visited[0] = false;
        bfs_edge_centric_kernel<<<num_blocks, num_threads_per_block>>>(
            d_coo_graph_view, to_span(d_levels), to_span(d_new_vertex_visited), current_level);
        new_vertex_visited = d_new_vertex_visited[0];
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
    return current_level - 1;
}
