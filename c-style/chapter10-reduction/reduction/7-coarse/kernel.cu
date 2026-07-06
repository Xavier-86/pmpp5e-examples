
#include "common.h"
#include "timer.h"

#include <cuda/atomic>

#define BLOCK_DIM 1024
#define WARP_SIZE 32
#define COARSE_FACTOR 16

__device__ __inline__ float warp_reduce(float val) {
    float partialSum = val;
    for(unsigned int stride = WARP_SIZE/2; stride > 0; stride /= 2) {
        partialSum += __shfl_down_sync(0xffffffff, partialSum, stride);
    }
    return partialSum;
}

__global__ void reduce_kernel(float* input, float* sum, unsigned int N) {

    unsigned int segment = COARSE_FACTOR*2*blockDim.x*blockIdx.x;
    unsigned int i = segment + threadIdx.x;

    // Load data to registers
    float partialSum = 0.0f;
    for(unsigned int tile = 0; tile < COARSE_FACTOR*2; ++tile) {
        partialSum += input[i + tile*BLOCK_DIM];
    }

    // Reduction tree with shuffle instructions
    partialSum = warp_reduce(partialSum);

    // Combine partial sums in shared memory
    __shared__ float partialSums_s[BLOCK_DIM/WARP_SIZE];
    if(threadIdx.x%WARP_SIZE == 0) {
        partialSums_s[threadIdx.x/WARP_SIZE] = partialSum;
    }
    __syncthreads();

    if(threadIdx.x < WARP_SIZE) {

        // Reduction tree with shuffle instructions
        float partialSum = partialSums_s[threadIdx.x];
        partialSum = warp_reduce(partialSum);

        // Accumulate partial sum
        if(threadIdx.x == 0) {
            cuda::atomic_ref<float, cuda::thread_scope_device> sum_ref(*sum);
            sum_ref.fetch_add(partialSum, cuda::memory_order_relaxed);
        }

    }

}


float reduce_gpu(float* input, unsigned int N) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate memory
    cudaEventRecord(start);
    float *input_d;
    cudaMalloc((void**) &input_d, N*sizeof(float));
    float *sum_d;
    cudaMalloc((void**) &sum_d, sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(input_d, input, N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(sum_d, 0, sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    const unsigned int numThreadsPerBlock = BLOCK_DIM;
    const unsigned int numElementsPerBlock = COARSE_FACTOR*2*numThreadsPerBlock;
    const unsigned int numBlocks = (N + numElementsPerBlock - 1)/numElementsPerBlock;
    reduce_kernel <<< numBlocks, numThreadsPerBlock >>> (input_d, sum_d, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    float sum;
    cudaMemcpy(&sum, sum_d, sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free memory
    cudaEventRecord(start);
    cudaFree(input_d);
    cudaFree(sum_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return sum;

}

