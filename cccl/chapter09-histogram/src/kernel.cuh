// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp" // span+in

#include <cuda/atomic>     // cuda::atomic_ref
#include <cuda/std/limits> // std::numeric_limits

using pixel_t                = uint8_t;
inline constexpr int NumBins = cuda::std::numeric_limits<pixel_t>::max() + 1;

using image_t                = span_in<pixel_t>;
using bins_t                 = span_out<unsigned>;

inline void histogram_cpu(image_t image, bins_t bins) {
    for (auto pixel : image) {
        ++bins[pixel];
    }
}

//---------------------------------------------------------------------------------------------
// Histogram Kernel (no shared memory)

__global__
void histogram_kernel(image_t image, bins_t bins) {
    using atomic_ref_t = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
    int i              = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < image.size()) {
        auto pixel = image[i];
        atomic_ref_t{bins[pixel]}.fetch_add(1, cuda::memory_order_relaxed);
    }
}

//---------------------------------------------------------------------------------------------
// Histogram Kernel with shared memory

__global__
void histogram_smem_kernel(image_t image, bins_t bins) {
    using atomic_ref_t      = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
    using smem_atomic_ref_t = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;
    __shared__ unsigned bins_smem[NumBins];
    for (int b = threadIdx.x; b < NumBins; b += blockDim.x) {
        bins_smem[b] = 0;
    }
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < image.size()) {
        auto pixel = image[i];
        smem_atomic_ref_t{bins_smem[pixel]}.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < NumBins; b += blockDim.x) {
        if (bins_smem[b] > 0) {
            atomic_ref_t{bins[b]}.fetch_add(bins_smem[b], cuda::memory_order_relaxed);
        }
    }
}

//---------------------------------------------------------------------------------------------
// Histogram Kernel with shared memory and coarsening

inline constexpr int CoarseFactor = 64;

__global__
void histogram_coarse_kernel(image_t image, bins_t bins) {
    using atomic_ref_t      = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
    using smem_atomic_ref_t = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;
    __shared__ unsigned bins_smem[NumBins];
    for (int b = threadIdx.x; b < NumBins; b += blockDim.x) {
        bins_smem[b] = 0;
    }
    __syncthreads();
    int segment = CoarseFactor * blockIdx.x * blockDim.x;
    for (int c = 0; c < CoarseFactor; ++c) {
        int i = segment + c * blockDim.x + threadIdx.x;
        if (i < image.size()) {
            auto pixel = image[i];
            smem_atomic_ref_t{bins_smem[pixel]}.fetch_add(1, cuda::memory_order_relaxed);
        }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < NumBins; b += blockDim.x) {
        if (bins_smem[b] > 0) {
            atomic_ref_t{bins[b]}.fetch_add(bins_smem[b], cuda::memory_order_relaxed);
        }
    }
}

//---------------------------------------------------------------------------------------------
// Histogram Kernel with distributed shared memory (requires compute capability 9.0+)

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// Example from CUDA programming guide
// (https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#distributed-shared-memory)
__global__
void histogram_dsmem_kernel(image_t image, bins_t bins, int bins_per_block) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ unsigned smem[];
    using atomic_ref_t = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
    int tid            = cg::this_grid().thread_rank();
    // Cluster initialization, size and calculating local bin offsets.
    auto cluster            = cg::this_cluster();
    int  cluster_block_rank = cluster.block_rank();
    int  cluster_size       = cluster.dim_blocks().x;

    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x) {
        smem[i] = 0; // Initialize shared memory histogram to zeros
    }
    // cluster synchronization ensures that shared memory is initialized to zero in
    // all thread blocks in the cluster. It also ensures that all thread blocks
    // have started executing and they exist concurrently.
    cluster.sync();

    for (auto i = tid; i < image.size(); i += blockDim.x * gridDim.x) {
        int  pixel  = image[i]; // promotion
        auto bin_id = pixel;
        // Find destination block rank and offset for computing
        // distributed shared memory histogram
        int dst_block_rank = bin_id / bins_per_block;
        int dst_offset     = bin_id % bins_per_block;
        // Pointer to target block shared memory
        auto dst_smem_ptr = cluster.map_shared_rank(smem, dst_block_rank);
        // Perform atomic update of the histogram bin
        atomic_ref_t{dst_smem_ptr[dst_offset]}.fetch_add(1, cuda::memory_order_relaxed);
    }
    // cluster synchronization is required to ensure all distributed shared
    // memory operations are completed and no thread block exits while
    // other thread blocks are still accessing distributed shared memory
    cluster.sync();
    // Perform global memory histogram, using the local distributed memory histogram
    auto block_bins = bins.subspan(cluster_block_rank * bins_per_block, bins_per_block);
    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x) {
        atomic_ref_t{block_bins[i]}.fetch_add(smem[i], cuda::memory_order_relaxed);
    }
#endif // __CUDA_ARCH__ >= 900
}
