// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "kernel.cuh" // matrix_multiplication_smem_tiling_kernel, matrix_multiplication_single_thread_tiling_kernel, matrix_multiplication_multiple_thread_tiling_kernel, matrix_multiplication_multiple_thread_tiling_register_reuse_kernel, matrix_multiplication_warp_thread_tiling_kernel, matrix_multiplication_software_pipelining_kernel
#include "nvbench_utils.hpp" // stopping_criterion("fixed");
#include "span_utils.hpp"    // to_mdspan

#include <cublas_v2.h>            // cublasCreate
#include <cuda/cmath>             // cuda::ceil_div
#include <nvbench/exec_tag.cuh>   // nvbench::exec_tag::sync
#include <nvbench/nvbench.cuh>    // nvbench
#include <thrust/device_vector.h> // thrust::device_vector

inline constexpr int SizeStart = 8;
inline constexpr int SizeEnd   = 13;

//------------------------------------------------------------------------------------------------
// Matrix multiplication CUBLAS

void matrix_multiplication_cublas_benchmark(nvbench::state& state) {
    auto                         N = state.get_int64("Size"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    auto                         A_ptr = thrust::raw_pointer_cast(d_A.data());
    auto                         B_ptr = thrust::raw_pointer_cast(d_B.data());
    auto                         C_ptr = thrust::raw_pointer_cast(d_C.data());
    float                        alpha = 1.0f;
    float                        beta  = 0.0f;
    cublasHandle_t               handle{};
    cublasCreate(&handle);
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, B_ptr, N, A_ptr, N, &beta,
                    C_ptr, N);
    });
    cublasDestroy(handle);
}
NVBENCH_BENCH(matrix_multiplication_cublas_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(SizeStart, SizeEnd))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// Matrix multiplication with shared memory tiling kernel

void matrix_multiplication_smem_tiling_kernel_benchmark(nvbench::state& state) {
    auto                         N = state.get_int64("Size"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    dim3                         num_threads_per_block(TileDim, TileDim);
    dim3 num_blocks(cuda::ceil_div(N, TileDim), cuda::ceil_div(N, TileDim)); // X: N, Y: M
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec([&](nvbench::launch&) {
        matrix_multiplication_smem_tiling_kernel<<<num_blocks, num_threads_per_block>>>(
            to_mdspan(d_A, N, N), to_mdspan(d_B, N, N), to_mdspan(d_C, N, N));
    });
}
NVBENCH_BENCH(matrix_multiplication_smem_tiling_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(SizeStart, SizeEnd))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// Matrix multiplication with shared memory tiling and single thread tile kernel

void matrix_multiplication_single_thread_tiling_kernel_benchmark(nvbench::state& state) {
    using namespace single_thread_tiling;
    auto                         N = state.get_int64("Size"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    dim3 num_blocks(cuda::ceil_div(N, TileDim_N), cuda::ceil_div(N, TileDim_M)); // X: N, Y: M
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec([&](nvbench::launch&) {
        matrix_multiplication_single_thread_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, N, N), to_mdspan(d_B, N, N), to_mdspan(d_C, N, N));
    });
}
NVBENCH_BENCH(matrix_multiplication_single_thread_tiling_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(SizeStart, SizeEnd))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// Matrix multiplication with tiling and multiple registers kernel

void matrix_multiplication_multiple_thread_tiling_kernel_benchmark(nvbench::state& state) {
    using namespace multiple_thread_tiling;
    auto                         N = state.get_int64("Size"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    dim3 num_blocks(cuda::ceil_div(N, TileDim_N), cuda::ceil_div(N, TileDim_M)); // X: N, Y: M
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec([&](nvbench::launch&) {
        matrix_multiplication_multiple_thread_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, N, N), to_mdspan(d_B, N, N), to_mdspan(d_C, N, N));
    });
}
NVBENCH_BENCH(matrix_multiplication_multiple_thread_tiling_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(SizeStart, SizeEnd))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// Matrix multiplication with tiling and registers reuse kernel

void matrix_multiplication_multiple_thread_tiling_register_reuse_kernel_benchmark(
    nvbench::state& state) {
    using namespace multiple_thread_tiling;
    auto                         N = state.get_int64("Size"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    dim3 num_blocks(cuda::ceil_div(N, TileDim_N), cuda::ceil_div(N, TileDim_M)); // X: N, Y: M
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec([&](nvbench::launch&) {
        matrix_multiplication_multiple_thread_tiling_register_reuse_kernel //
            <<<num_blocks, BlockDim>>>(to_mdspan(d_A, N, N), to_mdspan(d_B, N, N),
                                       to_mdspan(d_C, N, N));
    });
}
NVBENCH_BENCH(matrix_multiplication_multiple_thread_tiling_register_reuse_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(SizeStart, SizeEnd))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// Matrix multiplication with warp and thread tiling

void matrix_multiplication_warp_thread_tiling_kernel_benchmark(nvbench::state& state) {
    using namespace warp_tiling;
    auto                         N = state.get_int64("Size"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    dim3 num_blocks(cuda::ceil_div(N, TileDim_N), cuda::ceil_div(N, TileDim_M)); // X: N, Y: M
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec([&](nvbench::launch&) {
        matrix_multiplication_warp_thread_tiling_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, N, N), to_mdspan(d_B, N, N), to_mdspan(d_C, N, N));
    });
}
NVBENCH_BENCH(matrix_multiplication_warp_thread_tiling_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(SizeStart, SizeEnd))
    .set_stopping_criterion("fixed");

//------------------------------------------------------------------------------------------------
// Matrix multiplication with warp and thread tiling

void matrix_multiplication_software_pipelining_kernel_benchmark(nvbench::state& state) {
    using namespace warp_tiling;
    auto                         N = state.get_int64("Size"); // 2^7 to 2^10
    thrust::device_vector<float> d_A(N * N, 3.14f);
    thrust::device_vector<float> d_B(N * N, 3.14f);
    thrust::device_vector<float> d_C(N * N, 0);
    dim3 num_blocks(cuda::ceil_div(N, TileDim_N), cuda::ceil_div(N, TileDim_M)); // X: N, Y: M
    state.add_global_memory_reads<float>(N * N * 2);
    state.add_global_memory_writes<float>(N * N);
    state.exec([&](nvbench::launch&) {
        matrix_multiplication_software_pipelining_kernel<<<num_blocks, BlockDim>>>(
            to_mdspan(d_A, N, N), to_mdspan(d_B, N, N), to_mdspan(d_C, N, N));
    });
}
NVBENCH_BENCH(matrix_multiplication_software_pipelining_kernel_benchmark)
    .add_int64_power_of_two_axis("Size", nvbench::range(SizeStart, SizeEnd))
    .set_stopping_criterion("fixed");
