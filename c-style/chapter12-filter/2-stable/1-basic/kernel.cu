
#include <assert.h>

#include "common.h"
#include "timer.h"

#define BLOCK_DIM 1024

__device__ unsigned int gridExclusiveScan(unsigned int v, unsigned int* partialSums, unsigned int* flags);

__global__ void filter_kernel(unsigned int* input, unsigned int* output, unsigned int N, unsigned int* outputSize, unsigned int* partialSums, unsigned int* flags) {
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned int val = input[i];
    unsigned int keep = cond(val)?1:0;
    unsigned int offset = gridExclusiveScan(keep, partialSums, flags);
    if(keep) {
        output[offset] = val;
    }
    if(i == N - 1) {
        *outputSize = offset + keep;
    }
}

unsigned int filter_gpu(unsigned int* input, unsigned int* output, unsigned int N) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Configurations
    unsigned int numThreadsPerBlock = BLOCK_DIM;
    assert(N%numThreadsPerBlock == 0);
    unsigned int numBlocks = (N + numThreadsPerBlock - 1)/numThreadsPerBlock;

    // Allocate GPU memory
    cudaEventRecord(start);
    unsigned int *input_d;
    unsigned int *output_d;
    unsigned int *outputSize_d;
    cudaMalloc((void**) &input_d, N*sizeof(unsigned int));
    cudaMalloc((void**) &output_d, N*sizeof(unsigned int));
    cudaMalloc((void**) &outputSize_d, sizeof(unsigned int));
    unsigned int *partialSums_d;
    unsigned int *flags_d;
    cudaMalloc((void**) &partialSums_d, numBlocks*sizeof(unsigned int));
    cudaMalloc((void**) &flags_d, numBlocks*sizeof(unsigned int));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(input_d, input, N*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemset(outputSize_d, 0, sizeof(unsigned int));
    cudaMemset(flags_d, 0, numBlocks*sizeof(unsigned int));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    filter_kernel <<< numBlocks, numThreadsPerBlock >>> (input_d, output_d, N, outputSize_d, partialSums_d, flags_d);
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

__device__ unsigned int gridExclusiveScan(unsigned int v, unsigned int* partialSums, unsigned int* flags) {

    __shared__ unsigned int buffer1_s[BLOCK_DIM];
    __shared__ unsigned int buffer2_s[BLOCK_DIM];
    unsigned int* inBuffer_s = buffer1_s;
    unsigned int* outBuffer_s = buffer2_s;
    inBuffer_s[threadIdx.x] = v;
    __syncthreads();

    // Local scan
    for(unsigned int stride = 1; stride <= BLOCK_DIM/2; stride *= 2) {
        if(threadIdx.x >= stride) {
            outBuffer_s[threadIdx.x] = inBuffer_s[threadIdx.x] + inBuffer_s[threadIdx.x - stride];
        } else {
            outBuffer_s[threadIdx.x] = inBuffer_s[threadIdx.x];
        }
        __syncthreads();
        unsigned int* tmp = inBuffer_s;
        inBuffer_s = outBuffer_s;
        outBuffer_s = tmp;
    }

    // Scan partial sums
    __shared__ unsigned int prevPartialSum;
    if(threadIdx.x == 0) {

        if(blockIdx.x > 0) {

            // Wait for previous block to pass partial sum
            while(atomicAdd(&flags[blockIdx.x - 1], 0) == 0) {
                //__nanosleep(10);
                __threadfence();
            }

            // Read the previous block's partial sum
            prevPartialSum = partialSums[blockIdx.x - 1];

        } else {

            prevPartialSum = 0;

        }

        // Write this block's partial sum
        partialSums[blockIdx.x] = prevPartialSum + inBuffer_s[blockDim.x - 1];
        __threadfence();

        // Set this block's flag
        atomicAdd(&flags[blockIdx.x], 1);

    }
    __syncthreads();

    // Add
    return inBuffer_s[threadIdx.x] + prevPartialSum - 1;


}

