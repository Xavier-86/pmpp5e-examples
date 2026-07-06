// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "input_generation.cuh" // generate_distance_matrix
#include "kernel.cuh"           // floyd_warshall_gpu, dist_t, Infinity
#include "mdspan_utils.hpp"     // to_mdspan
#include "nvbench_utils.hpp"    // stopping_criterion("fixed");

#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector
#include <thrust/host_vector.h>   // thrust::host_vector

//=================================================================================================
// Floyd-Warshall GPU Benchmark

void floyd_warshall_benchmark(nvbench::state& state) {
    auto                        num_vertices = state.get_int64("NumVertices");
    auto                        num_elements = num_vertices * num_vertices;
    thrust::host_vector<dist_t> h_dist(num_elements);
    generate_distance_matrix(to_mdspan(h_dist, num_vertices, num_vertices));
    thrust::device_vector<dist_t> d_dist = h_dist;
    state.add_global_memory_reads<dist_t>(num_elements * num_vertices);
    state.add_global_memory_writes<dist_t>(num_elements * num_vertices);

    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer,
               [&](nvbench::launch&, auto& timer) {
                   d_dist = h_dist; // Reset the distance matrix for each benchmark iteration
                   timer.start();
                   floyd_warshall_gpu(to_mdspan(d_dist, num_vertices, num_vertices));
                   timer.stop();
               });
}
NVBENCH_BENCH(floyd_warshall_benchmark)
    .add_int64_power_of_two_axis("NumVertices", nvbench::range(8, 11)) // 256, 512, 1024, 2048
    .set_stopping_criterion("fixed");
