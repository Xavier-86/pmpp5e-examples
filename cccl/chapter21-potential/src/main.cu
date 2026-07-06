// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "check_result.hpp" // check_result
#include "kernel.cuh"       // potential_kernel
#include "span_utils.hpp"   // to_span

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("potential correctness", "[potential][correctness]") {
    thrust::default_random_engine rng(123456);
    auto                          log_size         = GENERATE(range(13, 15)); // 2^13 to 2^15
    auto                          num_atoms        = 1u << log_size;
    auto                          num_points       = 32;
    auto                          energy_grid_size = num_points * num_points * num_points;
    thrust::uniform_real_distribution<float> dist_1_to_100(1.0f, 100.0f);
    thrust::uniform_real_distribution<float> dist_1_to_num_point(1.0f,
                                                                 static_cast<float>(num_points));
    thrust::host_vector<float>               h_Q(num_atoms);
    thrust::host_vector<float>               h_X(num_atoms);
    thrust::host_vector<float>               h_Y(num_atoms);
    thrust::host_vector<float>               h_Z(num_atoms);
    thrust::host_vector<float>               h_energy_atom(energy_grid_size, 0.0f);
    thrust::host_vector<float>               h_energy_grid(energy_grid_size, 0.0f);
    for (int i = 0; i < num_atoms; i++) {
        h_Q[i] = dist_1_to_100(rng);
        h_X[i] = dist_1_to_num_point(rng);
        h_Y[i] = dist_1_to_num_point(rng);
        h_Z[i] = dist_1_to_num_point(rng);
    }
    potential_atom_centric_cpu(to_span(h_Q), to_span(h_X), to_span(h_Y), to_span(h_Z),
                               to_mdspan(h_energy_atom, num_points, num_points, num_points));
    potential_grid_centric_cpu(to_span(h_Q), to_span(h_X), to_span(h_Y), to_span(h_Z),
                               to_mdspan(h_energy_grid, num_points, num_points, num_points));
    check_results(h_energy_atom, h_energy_grid);
    thrust::device_vector<float> d_Q = h_Q;
    thrust::device_vector<float> d_X = h_X;
    thrust::device_vector<float> d_Y = h_Y;
    thrust::device_vector<float> d_Z = h_Z;
    //---------------------------------------------------------------------------------------------
    //  potential kernel - atom centric
    {
        thrust::device_vector<float> d_energy_grid(energy_grid_size, 0.0f);
        potential_atom_centric(to_span(d_Q), to_span(d_X), to_span(d_Y), to_span(d_Z),
                               to_mdspan(d_energy_grid, num_points, num_points, num_points));
        check_results(d_energy_grid, h_energy_grid);
    }
    //---------------------------------------------------------------------------------------------
    //  potential kernel - grid centric
    {
        thrust::device_vector<float> d_energy_grid(energy_grid_size, 0.0f);
        potential_grid_centric(to_span(d_Q), to_span(d_X), to_span(d_Y), to_span(d_Z),
                               to_mdspan(d_energy_grid, num_points, num_points, num_points));
        check_results(d_energy_grid, h_energy_grid);
    }
}

TEST_CASE("potential_atom_centric_cpu", "[potential][atom][cpu][benchmark]") {
    auto                       num_points       = 32;
    auto                       num_atoms        = 1u << GENERATE(range(13, 15)); // 2^13 to 2^15
    auto                       energy_grid_size = num_points * num_points * num_points;
    thrust::host_vector<float> h_Q(num_atoms, 3.14f);
    thrust::host_vector<float> h_X(num_atoms, 3.14f);
    thrust::host_vector<float> h_Y(num_atoms, 3.14f);
    thrust::host_vector<float> h_Z(num_atoms, 3.14f);
    thrust::host_vector<float> h_energy_grid(energy_grid_size, 0.0f);
    BENCHMARK("potential_atom_centric_cpu | num_items: " + std::to_string(num_atoms)) { //
        potential_atom_centric_cpu(to_span(h_Q), to_span(h_X), to_span(h_Y), to_span(h_Z),
                                   to_mdspan(h_energy_grid, num_points, num_points, num_points));
    };
}

TEST_CASE("potential_grid_centric_cpu", "[potential][grid][cpu][benchmark]") {
    auto                       num_points       = 32;
    auto                       num_atoms        = 1u << GENERATE(range(13, 15)); // 2^13 to 2^15
    auto                       energy_grid_size = num_points * num_points * num_points;
    thrust::host_vector<float> h_Q(num_atoms, 3.14f);
    thrust::host_vector<float> h_X(num_atoms, 3.14f);
    thrust::host_vector<float> h_Y(num_atoms, 3.14f);
    thrust::host_vector<float> h_Z(num_atoms, 3.14f);
    thrust::host_vector<float> h_energy_grid(energy_grid_size, 0.0f);
    BENCHMARK("potential_grid_centric_cpu | num_items: " + std::to_string(num_atoms)) { //
        potential_grid_centric_cpu(to_span(h_Q), to_span(h_X), to_span(h_Y), to_span(h_Z),
                                   to_mdspan(h_energy_grid, num_points, num_points, num_points));
    };
}
