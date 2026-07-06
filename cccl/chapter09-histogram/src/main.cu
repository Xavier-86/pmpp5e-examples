// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#include "host_utils.hpp" // CHECK_CUDA_ERROR
#include "kernel.cuh"     // histogram_kernel
#include "span_utils.hpp" // to_span

#include <catch2/benchmark/catch_benchmark.hpp>         // BENCHMARK
#include <catch2/catch_test_macros.hpp>                 // TEST_CASE
#include <catch2/generators/catch_generators_all.hpp>   // GENERATE
#include <catch2/generators/catch_generators_range.hpp> // range
#include <cub/cub.cuh>                                  // cub::DeviceHistogram
#include <cuda/cmath>                                   // ceil_div
#include <thrust/device_vector.h>                       // thrust::device_vector
#include <thrust/for_each.h>                            // thrust::for_each
#include <thrust/generate.h>                            // thrust::generate
#include <thrust/host_vector.h>                         // thrust::host_vector
#include <thrust/random.h>                              // thrust::uniform_int_distribution

TEST_CASE("histogram correctness", "[histogram][correctness]") {
    thrust::default_random_engine             rng(123456);
    thrust::uniform_int_distribution<pixel_t> dist;

    auto                          height     = GENERATE(2048, 4096);
    auto                          width      = GENERATE(2048, 4096);
    auto                          image_size = height * width;
    thrust::host_vector<pixel_t>  h_image(image_size);
    thrust::host_vector<unsigned> h_bins(NumBins, 0);
    thrust::generate(h_image.begin(), h_image.end(), [&] { return dist(rng); });
    histogram_cpu(to_span(h_image), to_span(h_bins));
    //---------------------------------------------------------------------------------------------
    // thrust::for_each / std::for_each (sequential)
    thrust::host_vector<unsigned> h_bins_std(NumBins, 0);
    thrust::for_each(h_image.begin(), h_image.end(), [&](auto pixel) { h_bins_std[pixel] += 1; });
    REQUIRE(h_bins_std == h_bins);
    //---------------------------------------------------------------------------------------------
    // Histogram Kernel (no shared memory)
    thrust::device_vector<pixel_t> d_image = h_image;
    {
        thrust::device_vector<unsigned> d_bins(NumBins, 0);
        int                             num_threads_per_block = 1024;
        int num_blocks = cuda::ceil_div(image_size, num_threads_per_block);
        histogram_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_image), to_span(d_bins));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_bins == h_bins);
    }
    //---------------------------------------------------------------------------------------------
    {
        // Histogram Kernel with shared memory
        thrust::device_vector<unsigned> d_bins(NumBins, 0);
        int                             num_threads_per_block = 1024;
        int num_blocks = cuda::ceil_div(image_size, num_threads_per_block);
        histogram_smem_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_image),
                                                                     to_span(d_bins));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_bins == h_bins);
    }
    //---------------------------------------------------------------------------------------------
    {
        // Histogram Kernel with shared memory and coarsening
        thrust::device_vector<unsigned> d_bins(NumBins, 0);
        int                             num_threads_per_block = 1024;
        int                             elements_per_block = CoarseFactor * num_threads_per_block;
        int                             num_blocks = cuda::ceil_div(image_size, elements_per_block);
        histogram_coarse_kernel<<<num_blocks, num_threads_per_block>>>(to_span(d_image),
                                                                       to_span(d_bins));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_bins == h_bins);
    }
    //---------------------------------------------------------------------------------------------
    // Histogram Kernel with distributed shared memory
    int compute_capability = 0;
    REQUIRE(cudaDeviceGetAttribute(&compute_capability, cudaDevAttrComputeCapabilityMajor, 0) ==
            cudaSuccess);
    if (compute_capability >= 9) {
        thrust::device_vector<unsigned> d_bins(NumBins, 0);
        cudaLaunchConfig_t              config = {};
        config.blockDim                        = 1024;
        config.gridDim                         = cuda::ceil_div(image_size, 1024);
        int cluster_size                       = 2; // size 2 is an example here
        int bins_per_block                     = NumBins / cluster_size;
        // dynamic shared memory size is per block.
        // Distributed shared memory size =  cluster_size * bins_per_block * sizeof(int)
        config.dynamicSmemBytes = bins_per_block * sizeof(unsigned);
        REQUIRE(cudaFuncSetAttribute((void*)histogram_dsmem_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     config.dynamicSmemBytes) == cudaSuccess);
        cudaLaunchAttribute attribute[1]{};
        attribute[0].id               = cudaLaunchAttributeClusterDimension;
        attribute[0].val.clusterDim.x = cluster_size;
        attribute[0].val.clusterDim.y = 1; //
        attribute[0].val.clusterDim.z = 1; //
        config.numAttrs               = 1;
        config.attrs                  = attribute;
        REQUIRE(cudaLaunchKernelEx(&config, histogram_dsmem_kernel, to_span(d_image),
                                   to_span(d_bins), bins_per_block) == cudaSuccess);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaGetLastError());
        REQUIRE(d_bins == h_bins);
    }
    //---------------------------------------------------------------------------------------------
    // CUB Histogram
    {
        thrust::device_vector<unsigned> d_bins_cub(NumBins, 0);
        auto                            d_image_ptr = thrust::raw_pointer_cast(d_image.data());
        auto                            d_bins_ptr  = thrust::raw_pointer_cast(d_bins_cub.data());
        size_t                          temp_storage_bytes = 0;
        cub::DeviceHistogram::HistogramEven(nullptr, temp_storage_bytes, d_image_ptr, d_bins_ptr,
                                            NumBins + 1, 0, NumBins, image_size);
        // Allocate temporary storage
        thrust::device_vector<std::byte> d_temp_storage(temp_storage_bytes);
        auto d_temp_storage_ptr = thrust::raw_pointer_cast(d_temp_storage.data());
        // Compute histograms
        cub::DeviceHistogram::HistogramEven(d_temp_storage_ptr, temp_storage_bytes, d_image_ptr,
                                            d_bins_ptr, NumBins + 1, 0, NumBins, image_size);
        REQUIRE(d_bins_cub == h_bins);
    }
}

TEST_CASE("histogram_cpu", "[histogram][cpu][benchmark]") {
    auto                          size = 1u << GENERATE(range(10, 15));
    thrust::host_vector<pixel_t>  h_image(size * size, 123);
    thrust::host_vector<unsigned> h_bins(NumBins, 0);
    BENCHMARK("histogram_cpu: " + std::to_string(size) + "x" + std::to_string(size)) { //
        return histogram_cpu(to_span(h_image), to_span(h_bins));
    };
}
