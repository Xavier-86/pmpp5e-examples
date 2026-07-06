// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp" // CHECK_CUDA_ERROR
#include "kernel.cuh"     // vecadd_performance_kernel
#include "span_utils.hpp" // to_span

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <cuda/cmath>                                 // ceil_div
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("vecadd_performance correctness", "[vecadd_performance][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> distrib(0, 10);

    auto                       log_size  = GENERATE(range(18, 25)); // 2^18 to 2^25
    auto                       num_items = 1u << log_size;
    thrust::host_vector<float> h_x(num_items); // 2^log_size
    thrust::host_vector<float> h_y(num_items);
    thrust::host_vector<float> h_z(num_items);
    thrust::generate(h_x.begin(), h_x.end(), [&] { return distrib(rng); });
    thrust::generate(h_y.begin(), h_y.end(), [&] { return distrib(rng); });
    thrust::device_vector<float> d_x = h_x;
    thrust::device_vector<float> d_y = h_y;
    thrust::device_vector<float> d_z_kernel(num_items);
    INFO("Testing: 2^" << log_size);

    vecadd_cpu(to_span(h_x), to_span(h_y), to_span(h_z));
    assert(num_items % ElementsPerThread == 0);

    constexpr int num_threads_per_block = 1024;
    auto          num_items_vec         = num_items / ElementsPerThread;
    auto          num_blocks            = cuda::ceil_div(num_items_vec, num_threads_per_block);
    vecadd_performance_kernel<<<num_blocks, num_threads_per_block>>>(
        to_span(d_x), to_span(d_y), to_span(d_z_kernel), num_items_vec);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());
    // more complex floating-point operations require a tolerance comparison
    REQUIRE(h_z == d_z_kernel);
}

TEST_CASE("vecadd_cpu", "[vecadd][cpu][benchmark]") {
    auto                       num_items = 1u << GENERATE(range(18, 25)); // 2^18 to 2^25
    thrust::host_vector<float> h_x(num_items, 3.14f);                     // 2^log_size
    thrust::host_vector<float> h_y(num_items, 3.14f);
    thrust::host_vector<float> h_z(num_items, 3.14f);

    BENCHMARK("vecadd_cpu | num_items: " + std::to_string(num_items)) { //
        vecadd_cpu(to_span(h_x), to_span(h_y), to_span(h_z));
    };
}
