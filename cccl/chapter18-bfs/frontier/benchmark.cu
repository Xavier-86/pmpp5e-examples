// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "bfs_frontier_kernel.cuh"   // bfs_direction_optimizing_kernel
#include "graph_common.hpp"          // csr_graph_view_t
#include "span_utils.hpp"            // to_span
#include "sparse_matrix/parsing.hpp" // mtx_csr_parsing

#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <string_view>            // std::string_view
#include <thrust/device_vector.h> // thrust::device_vector

//-------------------------------------------------------------------------------------------------
// BFS Frontier Kernel

void bfs_frontier_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                                 = state.get_string("Graph Name");
    auto [num_vertices, _1, num_edges, h_src_offsets, h_dst, _2] = mtx_csr_parsing(matrix_name);
    auto                        source                           = 0;
    thrust::device_vector<int>  d_src_offsets                    = h_src_offsets;
    thrust::device_vector<int>  d_dst                            = h_dst;
    csr_graph_view_t            d_csr_graph_view{num_vertices, num_edges, to_span(d_src_offsets),
                                      to_span(d_dst)};
    thrust::device_vector<bool> d_new_vertex_visited(1);
    thrust::device_vector<int>  d_levels(num_vertices, Unvisited);
    thrust::device_vector<int>  d_prev_frontier(num_vertices);
    thrust::device_vector<int>  d_current_frontier(num_vertices);
    thrust::device_vector<int>  d_current_frontier_size(1);
    state.add_global_memory_reads<int>(num_vertices + num_edges);
    state.add_global_memory_writes<int>(num_vertices);

    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch&, //
                                                                       auto& timer) {
        timer.start();
        bfs_frontier_gpu(d_csr_graph_view, source, d_levels, d_prev_frontier, d_current_frontier,
                         d_current_frontier_size);
        timer.stop();
        thrust::fill(d_levels.begin(), d_levels.end(), Unvisited);
    });
}
NVBENCH_BENCH(bfs_frontier_kernel_benchmark)
    .add_string_axis("Graph Name",
                     {"../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// BFS Frontier Kernel with block-level synchronization

void bfs_block_sync_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                                 = state.get_string("Graph Name");
    auto [num_vertices, _1, num_edges, h_src_offsets, h_dst, _2] = mtx_csr_parsing(matrix_name);
    auto                        source                           = 0;
    thrust::device_vector<int>  d_src_offsets                    = h_src_offsets;
    thrust::device_vector<int>  d_dst                            = h_dst;
    csr_graph_view_t            d_csr_graph_view{num_vertices, num_edges, to_span(d_src_offsets),
                                      to_span(d_dst)};
    thrust::device_vector<bool> d_new_vertex_visited(1);
    thrust::device_vector<int>  d_levels(num_vertices, Unvisited);
    thrust::device_vector<int>  d_current_level(1, 0);
    thrust::device_vector<int>  d_prev_frontier(num_vertices);
    thrust::device_vector<int>  d_current_frontier(num_vertices);
    thrust::device_vector<int>  d_current_frontier_size(1);
    state.add_global_memory_reads<int>(num_vertices + num_edges);
    state.add_global_memory_writes<int>(num_vertices);
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch&, //
                                                                       auto& timer) {
        timer.start();
        bfs_block_sync_gpu(d_csr_graph_view, source, d_levels, d_prev_frontier, d_current_frontier,
                           d_current_frontier_size);
        timer.stop();
        thrust::fill(d_levels.begin(), d_levels.end(), Unvisited);
    });
}
NVBENCH_BENCH(bfs_block_sync_kernel_benchmark)
    .add_string_axis("Graph Name",
                     {"../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// BFS Frontier Kernel with grid-level synchronization

#if !defined(__CUDACC_DEBUG__)

void bfs_grid_sync_kernel_benchmark(nvbench::state& state) {
    std::string_view matrix_name                                 = state.get_string("Graph Name");
    auto [num_vertices, _1, num_edges, h_src_offsets, h_dst, _2] = mtx_csr_parsing(matrix_name);
    auto                        source                           = 0;
    thrust::device_vector<int>  d_src_offsets                    = h_src_offsets;
    thrust::device_vector<int>  d_dst                            = h_dst;
    csr_graph_view_t            d_csr_graph_view{num_vertices, num_edges, to_span(d_src_offsets),
                                      to_span(d_dst)};
    thrust::device_vector<bool> d_new_vertex_visited(1);
    thrust::device_vector<int>  d_levels(num_vertices, Unvisited);
    thrust::device_vector<int>  d_current_level(1, 0);
    thrust::device_vector<int>  d_prev_frontier(num_vertices);
    thrust::device_vector<int>  d_current_frontier(num_vertices);
    thrust::device_vector<int>  d_current_frontier_size(1);
    int                         device_id                   = 0;
    int                         supports_cooperative_launch = 0;
    cudaGetDevice(&device_id);
    cudaDeviceGetAttribute(&supports_cooperative_launch, cudaDevAttrCooperativeLaunch, device_id);
    if (!supports_cooperative_launch) {
        return;
    }
    int multi_processor_count = 0; // maximum number of blocks per SM
    CHECK_CUDA_ERROR(
        cudaDeviceGetAttribute(&multi_processor_count, cudaDevAttrMultiProcessorCount, device_id));
    state.add_global_memory_reads<int>(num_vertices + num_edges);
    state.add_global_memory_writes<int>(num_vertices);

    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch&, //
                                                                       auto& timer) {
        timer.start();
        bfs_grid_sync_gpu(d_csr_graph_view, source, multi_processor_count, d_levels,
                          d_prev_frontier, d_current_frontier, d_current_frontier_size);
        timer.stop();
        thrust::fill(d_levels.begin(), d_levels.end(), Unvisited);
    });
}
NVBENCH_BENCH(bfs_grid_sync_kernel_benchmark)
    .add_string_axis("Graph Name",
                     {"../data/roadNet-CA.mtx", "../data/loc-Gowalla.mtx",
                      "../data/com-Youtube.mtx"})
    .set_stopping_criterion("fixed");

#endif // !defined(__CUDACC_DEBUG__)
