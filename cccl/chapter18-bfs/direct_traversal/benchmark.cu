// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "bfs_direction_optimizing_kernel.cuh" // bfs_direction_optimizing_kernel
#include "bfs_edge_centric_kernel.cuh"         // bfs_edge_centric_kernel
#include "bfs_pull_kernel.cuh"                 // bfs_pull_kernel
#include "bfs_push_kernel.cuh"                 // bfs_push_kernel
#include "graph_common.hpp"                    // csr_graph_view_t
#include "nvbench_utils.hpp"                   // stopping_criterion("fixed");
#include "span_utils.hpp"                      // to_span
#include "sparse_matrix/parsing.hpp"           // mtx_csr_parsing

#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <random>                 // std::default_random_engine
#include <string_view>            // std::string_view
#include <thrust/device_vector.h> // thrust::device_vector

//-------------------------------------------------------------------------------------------------
// BFS Push Kernel

void bfs_push_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                                 = state.get_string("Graph Name");
    auto [num_vertices, _1, num_edges, h_src_offsets, h_dst, _2] = mtx_csr_parsing(matrix_name);
    thrust::device_vector<int>  d_src_offsets                    = h_src_offsets;
    thrust::device_vector<int>  d_dst                            = h_dst;
    csr_graph_view_t            d_csr_graph_view{num_vertices, num_edges, to_span(d_src_offsets),
                                      to_span(d_dst)};
    thrust::device_vector<bool> d_new_vertex_visited(1);
    thrust::device_vector<int>  d_levels(num_vertices, Unvisited);
    std::default_random_engine  rng(123456);
    std::uniform_int_distribution<int> dist(0, num_vertices - 1);
    int                                level_sum = 0;
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch&,
                                                                       auto& timer) {
        auto source      = dist(rng);
        d_levels[source] = 0;
        timer.start();
        auto current_level = bfs_push_gpu(d_csr_graph_view, source, d_new_vertex_visited, d_levels);
        level_sum += current_level;
        timer.stop();
        thrust::fill(d_levels.begin(), d_levels.end(), Unvisited);
    });
    auto average_level = level_sum / state.get_criterion_params().get_int64("max-samples");
    state.add_global_memory_writes<int>(num_vertices * average_level + num_edges);
    state.add_global_memory_writes<int>(num_vertices);
}
NVBENCH_BENCH(bfs_push_kernel_benchmark)
    .add_string_axis("Graph Name",
                     {"../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// BFS Pull Kernel

void bfs_pull_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                                 = state.get_string("Graph Name");
    auto [num_vertices, _1, num_edges, h_dst_offsets, h_src, _2] = mtx_csc_parsing(matrix_name);
    thrust::device_vector<int>  d_dst_offsets                    = h_dst_offsets;
    thrust::device_vector<int>  d_src                            = h_src;
    csc_graph_view_t            d_csc_graph_view{num_vertices, num_edges, to_span(d_dst_offsets),
                                      to_span(d_src)};
    thrust::device_vector<bool> d_new_vertex_visited(1);
    thrust::device_vector<int>  d_levels(num_vertices, Unvisited);
    std::default_random_engine  rng(123456);
    std::uniform_int_distribution<int> dist(0, num_vertices - 1);
    int                                level_sum = 0;
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch&,
                                                                       auto& timer) {
        auto source      = dist(rng);
        d_levels[source] = 0;
        timer.start();
        auto current_level = bfs_pull_gpu(d_csc_graph_view, source, d_new_vertex_visited, d_levels);
        level_sum += current_level;
        timer.stop();
        thrust::fill(d_levels.begin(), d_levels.end(), Unvisited);
    });
    auto average_level = level_sum / state.get_criterion_params().get_int64("max-samples");
    state.add_global_memory_writes<int>((num_vertices + num_edges) * average_level);
    state.add_global_memory_writes<int>(num_vertices);
}
NVBENCH_BENCH(bfs_pull_kernel_benchmark)
    .add_string_axis("Graph Name",
                     {"../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// BFS Edge Centric Kernel

void bfs_edge_centric_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                         = state.get_string("Graph Name");
    auto [num_vertices, _1, num_edges, h_src, h_dst, _2] = mtx_coo_parsing(matrix_name);
    thrust::device_vector<int> d_src                     = h_src;
    thrust::device_vector<int> d_dst                     = h_dst;
    coo_graph_view_t d_coo_graph_view{num_vertices, num_edges, to_span(d_src), to_span(d_dst)};
    thrust::device_vector<bool>        d_new_vertex_visited(1);
    thrust::device_vector<int>         d_levels(num_vertices, Unvisited);
    std::default_random_engine         rng(123456);
    std::uniform_int_distribution<int> dist(0, num_vertices - 1);
    int                                level_sum = 0;
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer,
               [&](nvbench::launch&, auto& timer) {
                   auto source      = dist(rng);
                   d_levels[source] = 0;
                   timer.start();
                   auto current_level  = bfs_edge_centric_gpu(d_coo_graph_view, source,
                                                              d_new_vertex_visited, d_levels);
                   level_sum          += current_level;
                   timer.stop();
                   thrust::fill(d_levels.begin(), d_levels.end(), Unvisited);
               });
    auto average_level = level_sum / state.get_criterion_params().get_int64("max-samples");
    state.add_global_memory_writes<int>(num_edges * average_level);
    state.add_global_memory_writes<int>(num_vertices);
}
NVBENCH_BENCH(bfs_edge_centric_kernel_benchmark)
    .add_string_axis("Graph Name",
                     {"../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// BFS Direction Optimizing Kernel

void bfs_direction_optimizing_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                                 = state.get_string("Graph Name");
    auto [num_vertices, _1, num_edges, h_src_offsets, h_dst, _2] = mtx_csr_parsing(matrix_name);
    thrust::device_vector<int>  d_src_offsets                    = h_src_offsets;
    thrust::device_vector<int>  d_dst                            = h_dst;
    csr_graph_view_t            d_csr_graph_view{num_vertices, num_edges, to_span(d_src_offsets),
                                      to_span(d_dst)};
    thrust::device_vector<bool> d_new_vertex_visited(1);
    thrust::device_vector<int>  d_levels(num_vertices, Unvisited);
    std::default_random_engine  rng(123456);
    std::uniform_int_distribution<int> dist(0, num_vertices - 1);
    int                                level_sum = 0;
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer,
               [&](nvbench::launch&, auto& timer) {
                   auto source      = dist(rng);
                   d_levels[source] = 0;
                   timer.start();
                   auto current_level = bfs_direction_optimizing_gpu(
                       d_csr_graph_view, source, d_new_vertex_visited, d_levels);
                   level_sum += current_level;
                   timer.stop();
                   thrust::fill(d_levels.begin(), d_levels.end(), Unvisited);
               });
    auto average_level = level_sum / state.get_criterion_params().get_int64("max-samples");
    state.add_global_memory_writes<int>(num_edges * average_level);
    state.add_global_memory_writes<int>(num_vertices);
}
NVBENCH_BENCH(bfs_direction_optimizing_kernel_benchmark)
    .add_string_axis("Graph Name",
                     {"../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");
