// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#define ENABLE_FLASH_ATTENTION 0

#include "check_result.hpp"                            // check_result
#include "flash_attention_forward_baseline_kernel.cuh" // flash_attention_forward_baseline
#include "flash_attention_forward_cpu.h"               // flash_attention_forward_cpu
#include "flash_attention_forward_version1_kernel.cuh" // flash_attention_forward_v1
#include "mdspan_utils.hpp"                            // to_mdspan

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::uniform_int_distribution

TEST_CASE("flash_attention correctness", "[flash_attention][correctness]") {
    thrust::default_random_engine            rng(123456);
    thrust::uniform_real_distribution<float> dist(0, 1);
    constexpr int                            N = 4096;       // Sequence length
    constexpr int                            d = 128;        // head dimension
    thrust::host_vector<float>               h_Q(N * d);     // query
    thrust::host_vector<float>               h_K(N * d);     // key
    thrust::host_vector<float>               h_V(N * d);     // value
    thrust::host_vector<float>               h_O_ref(N * d); // output
    thrust::host_vector<float>               h_L_ref(N);     // L
    thrust::generate(h_Q.begin(), h_Q.end(), [&] { return dist(rng); });
    thrust::generate(h_K.begin(), h_K.end(), [&] { return dist(rng); });
    thrust::generate(h_V.begin(), h_V.end(), [&] { return dist(rng); });
    auto h_Q1     = to_mdspan(h_Q, N, d); // query
    auto h_K1     = to_mdspan(h_K, N, d); // key
    auto h_V1     = to_mdspan(h_V, N, d); // value

    auto h_O_ref1 = to_mdspan(h_O_ref, N, d); // output
    auto h_L_ref1 = to_mdspan(h_L_ref, N);    // L
    //---------------------------------------------------------------------------------------------
    thrust::device_vector<float> d_Q1 = h_Q;
    thrust::device_vector<float> d_K1 = h_K;
    thrust::device_vector<float> d_V1 = h_V;
    thrust::device_vector<float> d_O(N * d);
    thrust::device_vector<float> d_L(N);
    auto                         d_Q  = to_mdspan(d_Q1, N, d); // query
    auto                         d_K  = to_mdspan(d_K1, N, d); // key
    auto                         d_V  = to_mdspan(d_V1, N, d); // value
    auto                         d_O1 = to_mdspan(d_O, N, d);  // output
    auto                         d_L1 = to_mdspan(d_L, N);     // L
    //---------------------------------------------------------------------------------------------
    // CPU reference implementation
    {
        thrust::host_vector<float> h_S(N * N);                      // softmax (Q * K^T)
        auto                       h_S_ref1 = to_mdspan(h_S, N, N); // softmax (Q * K^T)
        cpu::flash_attention_forward(h_Q1, h_K1, h_V1, h_S_ref1, h_O_ref1, h_L_ref1);
    }
    //---------------------------------------------------------------------------------------------
    // GPU - Baseline version
    {
        thrust::device_vector<float> d_S(N * N);
        auto                         d_S1 = to_mdspan(d_S, N, N); // softmax (Q * K^T)
        baseline::flash_attention_forward(d_Q, d_K, d_V, d_S1, d_O1, d_L1);
        check_results(d_O, h_O_ref);
        check_results(d_L, h_L_ref);
    }
    //---------------------------------------------------------------------------------------------
    // GPU - Version 1
    {
        version1::flash_attention_forward(d_Q, d_K, d_V, d_O1, d_L1);
        check_results(d_O, h_O_ref);
        check_results(d_L, h_L_ref);
    }
}

TEST_CASE("flash_attention_cpu", "[flash_attention][cpu][benchmark]") {
    constexpr int              N = 1024; // Sequence length (smaller for CPU benchmark)
    constexpr int              d = 128;  // head dimension
    thrust::host_vector<float> h_Q(N * d, 3.14f);
    thrust::host_vector<float> h_K(N * d, 3.14f);
    thrust::host_vector<float> h_V(N * d, 3.14f);
    thrust::host_vector<float> h_S(N * N);
    thrust::host_vector<float> h_O(N * d);
    thrust::host_vector<float> h_L(N);
    auto                       h_Q1 = to_mdspan(h_Q, N, d);
    auto                       h_K1 = to_mdspan(h_K, N, d);
    auto                       h_V1 = to_mdspan(h_V, N, d);
    auto                       h_S1 = to_mdspan(h_S, N, N);
    auto                       h_O1 = to_mdspan(h_O, N, d);
    auto                       h_L1 = to_mdspan(h_L, N);
    BENCHMARK("cpu::flash_attention_forward | N=" + std::to_string(N) +
              ", d=" + std::to_string(d)) {
        cpu::flash_attention_forward(h_Q1, h_K1, h_V1, h_S1, h_O1, h_L1);
        return h_O[0]; // Return something to prevent optimization
    };
}
