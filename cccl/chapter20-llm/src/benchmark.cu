// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "flash_attention_forward_baseline_kernel.cuh" // baseline::flash_attention_forward
#include "flash_attention_forward_version1_kernel.cuh" // version1::flash_attention_forward
#include "mdspan_utils.hpp"                            // to_mdspan
#include "nvbench_utils.hpp"                           // stopping_criterion("fixed");

#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

inline constexpr int SeqLenStart = 10; // 2^10 = 1024
inline constexpr int SeqLenEnd   = 14; // 2^14 = 16384

//-------------------------------------------------------------------------------------------------
// Flash Attention Baseline (separate MM and softmax kernels)

void flash_attention_baseline_benchmark(nvbench::state& state) {
    auto                         N = state.get_int64("SeqLen"); // Sequence length
    auto                         d = 128;
    thrust::device_vector<float> d_Q(N * d, 3.14f); // query
    thrust::device_vector<float> d_K(N * d, 3.14f); // key
    thrust::device_vector<float> d_V(N * d, 3.14f); // value
    thrust::device_vector<float> d_S(N * N);        // softmax (Q * K^T)
    thrust::device_vector<float> d_O(N * d);        // output
    thrust::device_vector<float> d_L(N);            // normalization factor
    auto                         Q = to_mdspan(d_Q, N, d);
    auto                         K = to_mdspan(d_K, N, d);
    auto                         V = to_mdspan(d_V, N, d);
    auto                         S = to_mdspan(d_S, N, N);
    auto                         O = to_mdspan(d_O, N, d);
    auto                         L = to_mdspan(d_L, N);
    // Memory: reads Q, K, V; writes O, L, intermediate S (N*N)
    state.add_global_memory_reads<float>(3 * N * d);
    state.add_global_memory_writes<float>(N * d + N);
    state.exec(nvbench::exec_tag::sync,
               [&](nvbench::launch&) { baseline::flash_attention_forward(Q, K, V, S, O, L); });
}
NVBENCH_BENCH(flash_attention_baseline_benchmark)
    .add_int64_power_of_two_axis("SeqLen", nvbench::range(SeqLenStart, SeqLenEnd))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Flash Attention Version 1 (tiled, fused kernels with online softmax)

void flash_attention_version1_benchmark(nvbench::state& state) {
    auto                         N = state.get_int64("SeqLen"); // Sequence length
    auto                         d = 128;
    thrust::device_vector<float> d_Q(N * d, 3.14f); // query
    thrust::device_vector<float> d_K(N * d, 3.14f); // key
    thrust::device_vector<float> d_V(N * d, 3.14f); // value
    thrust::device_vector<float> d_O(N * d);        // output
    thrust::device_vector<float> d_L(N);            // normalization factor
    auto                         Q = to_mdspan(d_Q, N, d);
    auto                         K = to_mdspan(d_K, N, d);
    auto                         V = to_mdspan(d_V, N, d);
    auto                         O = to_mdspan(d_O, N, d);
    auto                         L = to_mdspan(d_L, N);
    // Memory: reads Q, K, V; writes O, L (no intermediate S matrix!)
    state.add_global_memory_reads<float>(3 * N * d);
    state.add_global_memory_writes<float>(N * d + N);
    state.exec(nvbench::exec_tag::sync,
               [&](nvbench::launch&) { version1::flash_attention_forward(Q, K, V, O, L); });
}
NVBENCH_BENCH(flash_attention_version1_benchmark)
    .add_int64_power_of_two_axis("SeqLen", nvbench::range(SeqLenStart, SeqLenEnd))
    .set_stopping_criterion("fixed");
