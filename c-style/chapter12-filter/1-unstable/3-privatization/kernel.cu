
#include "common.h"
#include "timer.h"

#include <cuda/atomic>

#define WARP_SIZE 32
#define BLOCK_DIM 1024

__global__ void filter_kernel(unsigned int* input, unsigned int* output, unsigned int N, unsigned int* outputSize) {

    // Declare and intialize private output list
    __shared__ unsigned int output_s[BLOCK_DIM];
    __shared__ unsigned int outputSize_s;
    if(threadIdx.x == 0) {
        outputSize_s = 0;
    }
    __syncthreads();

    // Filter in the private lists
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i < N) {
        unsigned int val = input[i];
        if(cond(val)) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_block> outputSize_s_ref(outputSize_s);
            unsigned int j = outputSize_s_ref.fetch_add(1, cuda::memory_order_relaxed);
            output_s[j] = val;
        }
    }
    __syncthreads();

    // Update the public counter
    __shared__ unsigned int j;
    if(threadIdx.x == 0) {
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> outputSize_ref(*outputSize);
        j = outputSize_ref.fetch_add(outputSize_s, cuda::memory_order_relaxed);
    }
    __syncthreads();

    // Write to the public list
    if(threadIdx.x < outputSize_s) {
        output[j + threadIdx.x] = output_s[threadIdx.x];
    }

}

unsigned int filter_gpu(unsigned int* input, unsigned int* output, unsigned int N) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    unsigned int *input_d;
    unsigned int *output_d;
    unsigned int *outputSize_d;
    cudaMalloc((void**) &input_d, N*sizeof(unsigned int));
    cudaMalloc((void**) &output_d, N*sizeof(unsigned int));
    cudaMalloc((void**) &outputSize_d, sizeof(unsigned int));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(input_d, input, N*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemset(outputSize_d, 0, sizeof(unsigned int));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    unsigned int numThreadsPerBlock = BLOCK_DIM;
    unsigned int numBlocks = (N + numThreadsPerBlock - 1)/numThreadsPerBlock;
    filter_kernel <<< numBlocks, numThreadsPerBlock >>> (input_d, output_d, N, outputSize_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(output, output_d, N*sizeof(unsigned int), cudaMemcpyDeviceToHost);
    unsigned int outputSize;
    cudaMemcpy(&outputSize, outputSize_d, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(input_d);
    cudaFree(output_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return outputSize;

}

