// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "bfs_frontier_kernel.cuh"   // bfs_push_kernel
#include "host_utils.hpp"            // CHECK_CUDA_ERROR
#include "span_utils.hpp"            // to_span
#include "sparse_matrix/parsing.hpp" // mtx_csr_parsing

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <random>                                     // std::default_random_engine
#include <string_view>                                // std::string_view
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/host_vector.h>                       // thrust::host_vector

TEST_CASE("bfs frontier correctness", "[bfs][frontier][correctness]") {
    std::string_view matrix_name = GENERATE("../data/1138_bus.mtx", "../data/nasa4704.mtx",
                                            "../data/mosfet2.mtx");

    auto [num_vertices, _1, num_edges, h_src_offsets, h_dst, _2] = mtx_csr_parsing(matrix_name);
    auto                     max                                 = num_vertices - 1;
    auto                     source = GENERATE_COPY(take(10, random(0, max)));
    csr_graph_view_t         h_csr_graph_view{num_vertices, num_edges, to_span(h_src_offsets),
                                      to_span(h_dst)};
    thrust::host_vector<int> h_levels(num_vertices, Unvisited);
    thrust::host_vector<int> h_prev_frontier(num_vertices);
    thrust::host_vector<int> h_current_frontier(num_vertices);
    bfs_frontier_cpu(h_csr_graph_view, source, to_span(h_levels), to_span(h_prev_frontier),
                     to_span(h_current_frontier));
    //---------------------------------------------------------------------------------------------
    //  bfs gpu
    thrust::device_vector<int> d_src_offsets = h_src_offsets;
    thrust::device_vector<int> d_dst         = h_dst;
    csr_graph_view_t           d_csr_graph_view{num_vertices, num_edges, to_span(d_src_offsets),
                                      to_span(d_dst)};
    thrust::device_vector<int> d_prev_frontier(num_vertices);
    thrust::device_vector<int> d_current_frontier(num_vertices);
    thrust::device_vector<int> d_current_frontier_size(1);
    //---------------------------------------------------------------------------------------------
    // BFS Frontier Kernel (baseline)
    {
        thrust::device_vector<int> d_levels(num_vertices, Unvisited);
        bfs_frontier_gpu(d_csr_graph_view, source, d_levels, d_prev_frontier, d_current_frontier,
                         d_current_frontier_size);
        REQUIRE(d_levels == h_levels);
    }
    //---------------------------------------------------------------------------------------------
    // BFS Frontier Kernel with Privatized Frontier
    {
        thrust::device_vector<int> d_levels(num_vertices, Unvisited);
        bfs_frontier_private_gpu(d_csr_graph_view, source, d_levels, d_prev_frontier,
                                 d_current_frontier, d_current_frontier_size);
        REQUIRE(d_levels == h_levels);
    }
    //-------------------------------------------------------------------------------------------------
    // BFS Frontier Kernel with block-level synchronization
    {
        thrust::device_vector<int> d_levels(num_vertices, Unvisited);
        bfs_block_sync_gpu(d_csr_graph_view, source, d_levels, d_prev_frontier, d_current_frontier,
                           d_current_frontier_size);
        REQUIRE(d_levels == h_levels);
    }
    //---------------------------------------------------------------------------------------------
    // cudaLaunchCooperativeKernel could not work in debug mode
#if !defined(__CUDACC_DEBUG__)
    // BFS Frontier Kernel with grid-level synchronization
    {
        // get device id and check if cooperative launch is supported
        int device_id                   = 0;
        int supports_cooperative_launch = 0;
        CHECK_CUDA_ERROR(cudaGetDevice(&device_id));
        CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&supports_cooperative_launch,
                                                cudaDevAttrCooperativeLaunch, device_id));
        REQUIRE(supports_cooperative_launch);
        int multi_processor_count = 0; // maximum number of blocks per SM
        CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&multi_processor_count,
                                                cudaDevAttrMultiProcessorCount, device_id));
        thrust::device_vector<int> d_levels(num_vertices, Unvisited);
        bfs_grid_sync_gpu(d_csr_graph_view, source, multi_processor_count, d_levels,
                          d_prev_frontier, d_current_frontier, d_current_frontier_size);
        REQUIRE(d_levels == h_levels);
    }
#endif // !defined(__CUDACC_DEBUG__)
}

TEST_CASE("bfs frontier benchmark", "[bfs][frontier][cpu][benchmark]") {
    std::string_view matrix_name = GENERATE("../data/nasa4704.mtx", "../data/mosfet2.mtx");
    auto [num_vertices, _1, num_edges, h_src_offsets, h_dst, _2] = mtx_csr_parsing(matrix_name);
    csr_graph_view_t           h_csr_graph_view{num_vertices, num_edges, to_span(h_src_offsets),
                                      to_span(h_dst)};
    thrust::host_vector<int>   h_levels(num_vertices, Unvisited);
    thrust::host_vector<int>   h_prev_frontier(num_vertices);
    thrust::host_vector<int>   h_current_frontier(num_vertices);
    std::default_random_engine rng(123456);
    std::uniform_int_distribution<int> dist(0, num_vertices - 1);

    BENCHMARK_ADVANCED("bfs_frontier_cpu | matrix: " +
                       std::string(matrix_name))(Catch::Benchmark::Chronometer meter) { //
        auto source      = dist(rng);
        h_levels[source] = 0;
        meter.measure([&] {
            bfs_frontier_cpu(h_csr_graph_view, source, to_span(h_levels), to_span(h_prev_frontier),
                             to_span(h_current_frontier));
        });
        thrust::fill(h_levels.begin(), h_levels.end(), Unvisited);
    };
}
