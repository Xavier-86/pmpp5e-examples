// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "input_generation.cuh" // generate_distance_matrix
#include "kernel.cuh"           // floyd_warshall_cpu, floyd_warshall_gpu
#include "mdspan_utils.hpp"     // to_mdspan

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE, REQUIRE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/host_vector.h>                       // thrust::host_vector

TEST_CASE("Floyd-Warshall correctness", "[floyd-warshall][correctness]") {
    auto num_vertices = GENERATE(64, 128, 256, 512);
    auto num_elements = num_vertices * num_vertices;
    INFO("num_vertices = " << num_vertices);
    //---------------------------------------------------------------------------------------------
    // Setup: generate input and compute CPU reference
    thrust::host_vector<dist_t> h_dist(num_elements);
    generate_distance_matrix(to_mdspan(h_dist, num_vertices, num_vertices));

    thrust::host_vector<dist_t> h_expected = h_dist;
    floyd_warshall_cpu(to_mdspan(h_expected, num_vertices, num_vertices));
    //---------------------------------------------------------------------------------------------
    // GPU Floyd-Warshall
    thrust::device_vector<dist_t> d_dist = h_dist;
    floyd_warshall_gpu(to_mdspan(d_dist, num_vertices, num_vertices));
    //---------------------------------------------------------------------------------------------
    REQUIRE(d_dist == h_expected);
}

TEST_CASE("Floyd-Warshall benchmark", "[floyd-warshall][benchmark]") {
    auto                        num_vertices = GENERATE(256, 512);
    auto                        num_elements = num_vertices * num_vertices;
    thrust::host_vector<dist_t> h_dist_orig(num_elements);
    generate_distance_matrix(to_mdspan(h_dist_orig, num_vertices, num_vertices));
    auto h_dist = h_dist_orig;

    BENCHMARK_ADVANCED("Floyd-Warshall CPU | N=" +
                       std::to_string(num_vertices))(Catch::Benchmark::Chronometer meter) {
        meter.measure([&] { floyd_warshall_cpu(to_mdspan(h_dist, num_vertices, num_vertices)); });
        h_dist = h_dist_orig;
    };
}
