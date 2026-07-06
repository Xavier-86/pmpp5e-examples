// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"     // smith_waterman_*
#include "span_utils.hpp" // to_span

#include <catch2/benchmark/catch_benchmark.hpp>       // BENCHMARK
#include <catch2/catch_test_macros.hpp>               // TEST_CASE, REQUIRE
#include <catch2/generators/catch_generators_all.hpp> // GENERATE
#include <thrust/device_vector.h>                     // thrust::device_vector
#include <thrust/generate.h>                          // thrust::generate
#include <thrust/host_vector.h>                       // thrust::host_vector
#include <thrust/random.h>                            // thrust::default_random_engine

//=================================================================================================
// Input generation

// Generate two sequences with controlled mutations
// The query sequence is generated from the reference sequence
// Simulates biological sequence alignment with ~80% matches, ~10% insertions, ~10% deletions
auto generate_sequences(int seq_length) {
    constexpr float                          ProbMatch  = 0.80f;
    constexpr float                          ProbInsert = 0.10f;
    thrust::default_random_engine            rng(123456);
    thrust::uniform_int_distribution<seq_t>  distrib(0, 255);
    thrust::uniform_real_distribution<float> prob_dist(0.0f, 1.0f);

    thrust::host_vector<seq_t> h_query(seq_length);
    thrust::host_vector<seq_t> h_reference(seq_length);
    thrust::generate(h_reference.begin(), h_reference.end(), [&]() { return distrib(rng); });

    int r = 0, q = 0;
    while (r < seq_length && q < seq_length) {
        float prob = prob_dist(rng);
        if (prob < ProbMatch) {
            h_query[q++] = h_reference[r++]; // Match: copy from reference
        }
        else if (prob < ProbMatch + ProbInsert) {
            h_query[q++] = static_cast<seq_t>(distrib(rng)); // Insertion: random value
        }
        else {
            ++r; // Deletion: skip reference position
        }
    }
    while (q < seq_length) {
        h_query[q++] = static_cast<seq_t>(distrib(rng)); // Fill remaining with random
    }
    return std::make_pair(h_query, h_reference);
}

//=================================================================================================

TEST_CASE("Smith-Waterman correctness", "[smith-waterman][correctness]") {
    auto seq_length = GENERATE(256, 512, 1024, 2048);
    int  length     = seq_length + 1; // Scoring matrix is (seq_length+1) x (seq_length+1)
    INFO("seq_length=" << seq_length << ", matrix=" << length << "x" << length);
    //---------------------------------------------------------------------------------------------
    // Setup: generate sequences
    auto [h_query, h_reference]              = generate_sequences(seq_length);
    thrust::device_vector<seq_t> d_query     = h_query;
    thrust::device_vector<seq_t> d_reference = h_reference;
    //---------------------------------------------------------------------------------------------
    thrust::host_vector<score_t> h_expected(length * length, 0);
    smith_waterman_cpu(to_span(h_query), to_span(h_reference),
                       to_mdspan(h_expected, length, length));
    //---------------------------------------------------------------------------------------------
    // Basic kernel
    {
        thrust::device_vector<score_t> d_sw_result(length * length, 0);
        smith_waterman_basic_gpu(to_span(d_query), to_span(d_reference),
                                 to_mdspan(d_sw_result, length, length));
        REQUIRE(d_sw_result == h_expected);
    }
    //---------------------------------------------------------------------------------------------
    // Square tiling kernel
    {
        thrust::device_vector<score_t> d_sw_result(length * length, 0);
        smith_waterman_square_gpu(to_span(d_query), to_span(d_reference),
                                  to_mdspan(d_sw_result, length, length));
        REQUIRE(d_sw_result == h_expected);
    }
    //---------------------------------------------------------------------------------------------
    // Hyper tiling kernel
    {
        thrust::device_vector<score_t> d_sw_result(length * length, 0);
        smith_waterman_hyper_gpu(to_span(d_query), to_span(d_reference),
                                 to_mdspan(d_sw_result, length, length));
        REQUIRE(d_sw_result == h_expected);
    }
}

TEST_CASE("Smith-Waterman benchmark", "[smith-waterman][benchmark]") {
    auto                         seq_length = GENERATE(1024, 2048, 4096);
    int                          length     = seq_length + 1;
    thrust::host_vector<seq_t>   h_query(seq_length, 123);
    thrust::host_vector<seq_t>   h_reference(seq_length, 61);
    thrust::host_vector<score_t> h_expected(length * length, 0);

    BENCHMARK("Smith-Waterman CPU | L=" + std::to_string(seq_length)) {
        smith_waterman_cpu(to_span(h_query), to_span(h_reference),
                           to_mdspan(h_expected, length, length));
        return h_expected[length * length - 1];
    };
}
