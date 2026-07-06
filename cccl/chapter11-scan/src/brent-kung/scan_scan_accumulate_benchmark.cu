// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "scan_scan_accumulate_kernel.cuh" // reduce_kernel
#include "span_utils.hpp"                  // to_span

#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

namespace inclusive_scan::brent_kung::scan_scan_accumulate {

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel (baseline) - Strategy: Scan-Scan-Accumulate

void scan_baseline_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    constexpr int                num_elements_per_block = 2 * BlockDim;
    auto num_blocks = cuda::ceil_div(d_input.size(), num_elements_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_baseline_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                       to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel_x2<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_baseline_kernel_benchmark)
    .set_name("brent_kung, scan_scan_accumulate: scan_baseline_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with shared memory - Strategy: Scan-Scan-Accumulate

void scan_smem_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    constexpr int                num_elements_per_block = 2 * BlockDim;
    auto num_blocks = cuda::ceil_div(d_input.size(), num_elements_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_smem_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                   to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel_x2<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_smem_kernel_benchmark)
    .set_name("brent_kung, scan_scan_accumulate: scan_smem_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with no division - Strategy: Scan-Scan-Accumulate

void scan_no_div_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    constexpr int                num_elements_per_block = 2 * BlockDim;
    auto num_blocks = cuda::ceil_div(d_input.size(), num_elements_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_no_div_kernel<<<num_blocks, BlockDim>>>(to_span(d_input), to_span(d_output),
                                                     to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_kernel_x2<<<num_blocks, BlockDim>>>(to_span(partial_sums), to_span(d_output));
    });
}
NVBENCH_BENCH(scan_no_div_kernel_benchmark)
    .set_name("brent_kung, scan_scan_accumulate: scan_no_div_kernel")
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
    .set_name("brent_kung, scan_scan_accumulate: scan_with_warp_shuffle_kernel")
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
        propagate_add_coarsening_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums),
                                                                  to_span(d_output));
    });
}
NVBENCH_BENCH(scan_with_coarsening_kernel_benchmark)
    .set_name("brent_kung, scan_scan_accumulate: scan_with_coarsening_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

//-------------------------------------------------------------------------------------------------
// Inclusive scan kernel with warp shuffle and register tiling - Strategy: Scan-Scan-Accumulate

void scan_with_register_tiling_kernel_benchmark(nvbench::state& state) {
    auto                         num_items = state.get_int64("Items");
    thrust::device_vector<float> d_input(num_items, 3.14f);
    thrust::device_vector<float> d_output(num_items);
    auto                         elements_per_block = BlockDim * CoarseFactor;
    auto                         num_blocks         = cuda::ceil_div(num_items, elements_per_block);
    thrust::device_vector<float> partial_sums(num_blocks);
    state.add_global_memory_reads<float>(num_items * 2 + num_blocks);
    state.add_global_memory_writes<float>(num_items + num_blocks);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        scan_with_register_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_span(d_input), to_span(d_output), to_span(partial_sums));
        thrust::inclusive_scan(partial_sums.begin(), partial_sums.end(),
                               partial_sums.begin()); // synchronous
        propagate_add_coarsening_kernel<<<num_blocks, BlockDim>>>(to_span(partial_sums),
                                                                  to_span(d_output));
    });
}
NVBENCH_BENCH(scan_with_register_tiling_kernel_benchmark)
    .set_name("brent_kung, scan_scan_accumulate: scan_with_register_tiling_kernel")
    .add_int64_power_of_two_axis("Items", nvbench::range(20, 24))
    .set_stopping_criterion("fixed");

} // namespace inclusive_scan::brent_kung::scan_scan_accumulate
