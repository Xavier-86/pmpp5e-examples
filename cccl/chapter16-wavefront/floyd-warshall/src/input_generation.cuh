// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "kernel.cuh"       // dist_t, Infinity
#include "mdspan_utils.hpp" // to_mdspan

#include <cuda/std/limits> // cuda::std::numeric_limits
#include <thrust/random.h> // thrust::default_random_engine

// Generate random distance matrix: ~50% edges with random weights [0,300], ~50% no edge (INF)
// Diagonal elements are 0 (distance from vertex to itself)
void generate_distance_matrix(mdspan_2D_out<dist_t> distance_matrix) {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_int_distribution<dist_t> value_dist(0, 600);
    auto                                     num_vertices = distance_matrix.extent(0);
    for (size_t i = 0; i < num_vertices; ++i) {
        for (size_t j = 0; j < num_vertices; ++j) {
            auto value            = value_dist(rng);
            distance_matrix(i, j) = (value > 300) ? Infinity : value;
        }
        distance_matrix(i, i) = 0; // Distance to self is always 0
    }
}
