// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh"        // smith_waterman_*
#include "mdspan_utils.hpp"  // to_mdspan
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_span

#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

//=================================================================================================
// Basic benchmark

void smith_waterman_basic_benchmark(nvbench::state& state) {
    auto                           seq_length = static_cast<int>(state.get_int64("seq_length"));
    int                            length     = seq_length + 1;
    thrust::device_vector<seq_t>   h_query(seq_length, 123);
    thrust::device_vector<seq_t>   h_reference(seq_length, 61);
    thrust::device_vector<score_t> h_expected(length * length, 0);
    state.add_global_memory_reads<seq_t>(seq_length * 2 + length * length);
    state.add_global_memory_writes<score_t>(length * length);
    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        smith_waterman_basic_gpu(to_span(h_query), to_span(h_reference),
                                 to_mdspan(h_expected, length, length));
    });
}
NVBENCH_BENCH(smith_waterman_basic_benchmark)
    .set_name("Smith-Waterman Basic")
    .add_int64_axis("seq_length", {1024, 2048, 4096, 8192});

//=================================================================================================
// Square tiling benchmark

void smith_waterman_square_benchmark(nvbench::state& state) {
    auto                           seq_length = static_cast<int>(state.get_int64("seq_length"));
    int                            length     = seq_length + 1;
    thrust::device_vector<seq_t>   h_query(seq_length, 123);
    thrust::device_vector<seq_t>   h_reference(seq_length, 61);
    thrust::device_vector<score_t> h_expected(length * length, 0);
    state.add_global_memory_reads<seq_t>(seq_length * 2 + length * length * 2);
    state.add_global_memory_writes<score_t>(length * length);
    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        smith_waterman_square_gpu(to_span(h_query), to_span(h_reference),
                                  to_mdspan(h_expected, length, length));
    });
}
NVBENCH_BENCH(smith_waterman_square_benchmark)
    .set_name("Smith-Waterman Square Tiling")
    .add_int64_axis("seq_length", {1024, 2048, 4096, 8192});

//=================================================================================================
// Hyper benchmark

void smith_waterman_hyper_benchmark(nvbench::state& state) {
    auto                           seq_length = static_cast<int>(state.get_int64("seq_length"));
    int                            length     = seq_length + 1;
    thrust::device_vector<seq_t>   h_query(seq_length, 123);
    thrust::device_vector<seq_t>   h_reference(seq_length, 61);
    thrust::device_vector<score_t> h_expected(length * length, 0);
    state.add_global_memory_reads<seq_t>(seq_length * 2 + length * length * 2);
    state.add_global_memory_writes<score_t>(length * length);
    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        smith_waterman_hyper_gpu(to_span(h_query), to_span(h_reference),
                                 to_mdspan(h_expected, length, length));
    });
}
NVBENCH_BENCH(smith_waterman_hyper_benchmark)
    .set_name("Smith-Waterman Hyper Tiling")
    .add_int64_axis("seq_length", {1024, 2048, 4096, 8192});
