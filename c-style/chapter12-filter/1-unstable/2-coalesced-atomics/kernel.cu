
#include "common.h"
#include "timer.h"

#include <cuda/atomic>

#define WARP_SIZE 32

__global__ void filter_kernel(unsigned int* input, unsigned int* output, unsigned int N, unsigned int* outputSize) {
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i < N) {
        unsigned int val = input[i];
        if(cond(val)) {
            unsigned int activeThreads = __activemask();
            unsigned int j;
            // Assign a leader thread
            unsigned int leader = __ffs(activeThreads) - 1;
            if(threadIdx.x%WARP_SIZE == leader) {
                // Find how many threads are active
                unsigned int numActive = __popc(activeThreads);
                // Have the leader perform the atomic operation
                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> outputSize_ref(*outputSize);
                j = outputSize_ref.fetch_add(numActive, cuda::memory_order_relaxed);
            }
            // Broadcast result to other threads
            j = __shfl_sync(activeThreads, j, leader);
            // Find the position of each active thread in the output
            unsigned int previousThreads = (1 << (threadIdx.x%WARP_SIZE)) - 1;
            unsigned int previousActiveThreads = activeThreads & previousThreads;
            unsigned int offset = __popc(previousActiveThreads);
            // Store the result
            output[j + offset] = val;
        }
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
    unsigned int numThreadsPerBlock = 1024;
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

