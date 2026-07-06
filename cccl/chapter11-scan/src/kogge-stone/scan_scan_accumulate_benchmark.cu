// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "nvbench_utils.hpp"               // stopping_criterion("fixed");
#include "scan_scan_accumulate_kernel.cuh" // reduce_kernel
#include "span_utils.hpp"                  // to_span

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

namespace inclusive_scan::kogge_stone::scan_scan_accumulate {

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel (baseline) - Strategy: Scan-Scan-Accumulate

void scan_baseline_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         num_blocks = cuda::ceil_div(d_input.size(), BlockDim);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_baseline_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                       to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_baseline_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_baseline_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with shared memory - Strategy: Scan-Scan-Accumulate

void scan_smem_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         num_blocks = cuda::ceil_div(d_input.size(), BlockDim);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_smem_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                   to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_smem_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_smem_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with double-buffering - Strategy: Scan-Scan-Accumulate

void scan_double_buffering_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         num_blocks = cuda::ceil_div(d_input.size(), BlockDim);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_double_buffering_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                               to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_double_buffering_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_double_buffering_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle - Strategy: Scan-Scan-Accumulate

void scan_with_warp_shuffle_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         num_blocks = cuda::ceil_div(d_input.size(), BlockDim);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_with_warp_shuffle_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                                to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_with_warp_shuffle_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_with_warp_shuffle_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and coarsening - Strategy: Scan-Scan-Accumulate

void scan_with_coarsening_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         elements_per_block = BlockDim * CoarseFactor;
    auto                         num_blocks         = cuda::ceil_div(num_items, elements_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_with_coarsening_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                              to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_coarsening_kernel<CoarseFactor>
            <<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_with_coarsening_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_with_coarsening_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and register tiling - Strategy: Scan-Scan-Accumulate

void scan_with_register_tiling_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         elements_per_block = BlockDim * CoarseFactorTiling;
    auto                         num_blocks         = cuda::ceil_div(num_items, elements_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_with_register_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_span(d_input), to_span(d_output), to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_coarsening_kernel<CoarseFactorTiling>
            <<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_with_register_tiling_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_with_register_tiling_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------

void scan_single_pass_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         elements_per_block = BlockDim * CoarseFactorTiling;
    auto                         num_blocks         = cuda::ceil_div(num_items, elements_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    thrust::device_vector<int>   block_counter(1, 0);
    thrust::device_vector<int>   flags(num_blocks, 0);
    state.add_global_memory_reads<float>(num_items + num_blocks);
    state.add_global_memory_writes<int>(num_blocks);
    state.add_global_memory_writes<float>(num_items);

    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        timer.start();
        scan_single_pass_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                          to_span(partial_sums),
                                                          to_span(block_counter), to_span(flags));
        timer.stop();
        thrust::fill(block_counter.begin(), block_counter.end(), 0);
        thrust::fill(flags.begin(), flags.end(), 0);
    });
}
NVBENCH_BENCH(scan_single_pass_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_single_pass_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel single pass with sleep - Strategy: Scan-Scan-Accumulate

void scan_single_pass_with_sleep_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         elements_per_block = BlockDim * CoarseFactorTiling;
    auto                         num_blocks         = cuda::ceil_div(num_items, elements_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    thrust::device_vector<int>   block_counter(1, 0);
    thrust::device_vector<int>   flags(num_blocks, 0);
    state.add_global_memory_reads<float>(num_items + num_blocks);
    state.add_global_memory_writes<int>(num_blocks);
    state.add_global_memory_writes<float>(num_items);

    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        timer.start();
        scan_single_pass_with_sleep_kernel<<<num_blocks, BlockDim>>>(
            to_span(d_input), to_span(d_output), to_span(partial_sums), to_span(block_counter),
            to_span(flags));
        timer.stop();
        thrust::fill(block_counter.begin(), block_counter.end(), 0);
        thrust::fill(flags.begin(), flags.end(), 0);
    });
}
NVBENCH_BENCH(scan_single_pass_with_sleep_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_single_pass_with_sleep_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel single pass with sleep - Strategy: Scan-Scan-Accumulate

void scan_single_pass_decoupled_kernel_benchmark(nvbench::state& state) {
    auto                            num_items = state.get_int64("Items");
    thrust::device_vector<float>    d_input(num_items, 3.14f);
    thrust::device_vector<float>    d_output(num_items);
    auto                            elements_per_block = BlockDim * CoarseFactorTiling;
    auto                            num_blocks = cuda::ceil_div(num_items, elements_per_block);
    thrust::device_vector<float>    partial_sums(num_blocks);
    thrust::device_vector<int>      block_counter(1, 0);
    thrust::device_vector<uint64_t> flags(num_blocks, 0);
    state.add_global_memory_reads<float>(num_items + num_blocks);
    state.add_global_memory_writes<uint64_t>(num_blocks);
    state.add_global_memory_writes<float>(num_items);

    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch&, auto& timer) {
        timer.start();
        scan_single_pass_decoupled_kernel<<<num_blocks, BlockDim>>>(
            to_span(d_input), to_span(d_output), to_span(block_counter), to_span(flags));
        timer.stop();
        thrust::fill(block_counter.begin(), block_counter.end(), 0);
        thrust::fill(flags.begin(), flags.end(), 0);
    });
}
NVBENCH_BENCH(scan_single_pass_decoupled_kernel_benchmark)
    .set_name("kogge_stone, scan_scan_accumulate: scan_single_pass_decoupled_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

} // namespace inclusive_scan::kogge_stone::scan_scan_accumulate
