// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "bfs_pull_kernel.cuh"       // bfs_pull_gpu
#include "graph_common.hpp"          // csc_graph_view_t
#include "span_utils.hpp"            // to_span
#include "sparse_matrix/parsing.hpp" // mtx_csc_parsing

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <random>                                     // std::default_random_engine
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/host_vector.h>                       // thrust::host_vector

TEST_CASE("bfs pull correctness", "[bfs][pull][correctness]") {
    std::string_view matrix_name = GENERATE("../data/1138_bus.mtx", "../data/nasa4704.mtx",
                                            "../data/mosfet2.mtx");

    auto [num_vertices, _1, num_edges, h_dst_offsets, h_src, _2] = mtx_csc_parsing(matrix_name);
    auto                     max                                 = num_vertices - 1;
    auto                     source = GENERATE_COPY(take(10, random(0, max)));
    csc_graph_view_t         h_csc_graph_view{num_vertices, num_edges, to_span(h_dst_offsets),
                                      to_span(h_src)};
    thrust::host_vector<int> h_levels(num_vertices, Unvisited);
    bfs_pull_cpu(h_csc_graph_view, source, to_span(h_levels));
    //---------------------------------------------------------------------------------------------
    //  bfs gpu
    thrust::device_vector<int> d_dst_offsets = h_dst_offsets;
    thrust::device_vector<int> d_src         = h_src;
    csc_graph_view_t           d_csc_graph_view{num_vertices, num_edges, to_span(d_dst_offsets),
                                      to_span(d_src)};

    thrust::device_vector<bool> d_new_vertex_visited(1);
    thrust::device_vector<int>  d_levels(num_vertices, Unvisited);
    bfs_pull_gpu(d_csc_graph_view, source, d_new_vertex_visited, d_levels);
    REQUIRE(d_levels == h_levels);
}

TEST_CASE("bfs pull benchmark", "[bfs][pull][cpu][benchmark]") {
    std::string_view matrix_name = GENERATE("../data/nasa4704.mtx", "../data/mosfet2.mtx");
    auto [num_vertices, _1, num_edges, h_dst_offsets, h_src, _2] = mtx_csc_parsing(matrix_name);
    csc_graph_view_t           h_csc_graph_view{num_vertices, num_edges, to_span(h_dst_offsets),
                                      to_span(h_src)};
    thrust::host_vector<int>   h_levels(num_vertices, Unvisited);
    std::default_random_engine rng(123456);
    std::uniform_int_distribution<int> dist(0, num_vertices - 1);

    BENCHMARK_ADVANCED("bfs_pull_cpu | matrix: " +
                       std::string(matrix_name))(Catch::Benchmark::Chronometer meter) { //
        auto source = dist(rng);
        meter.measure([&] { bfs_pull_cpu(h_csc_graph_view, source, to_span(h_levels)); });
        thrust::fill(h_levels.begin(), h_levels.end(), Unvisited);
    };
}
