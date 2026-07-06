
#include "common.h"
#include "timer.h"

#define BLOCK_DIM 1024

#define WARP_SIZE 32
#define NUM_WARPS (BLOCK_DIM/WARP_SIZE)

#define COARSE_FACTOR 8

__device__ inline int laneIdx() { return threadIdx.x % WARP_SIZE; }
__device__ inline int warpIdx() { return threadIdx.x / WARP_SIZE; }
__device__ inline float warpScan(float val) {
    #pragma unroll
    for(unsigned int stride = 1; stride < WARP_SIZE; stride *= 2) {
        float leftVal = __shfl_up_sync(0xffffffff, val, stride);
        if(laneIdx() >= stride) {
            val += leftVal;
        }
    }
    return val;
}

__device__ inline float blockScan(float val) {

    // Warp-level scan
    val = warpScan(val);

    // Collect warp partial sums
    __shared__ float warpSums[NUM_WARPS];
    if(laneIdx() == WARP_SIZE - 1) {
        warpSums[warpIdx()] = val;
    }
    __syncthreads();

    // Scan warp partial sums
    if(warpIdx() == 0) {
        float partialSum = (threadIdx.x < NUM_WARPS)?warpSums[threadIdx.x]:0.0f;
        partialSum = warpScan(partialSum);
        if(threadIdx.x < NUM_WARPS) {
            warpSums[threadIdx.x] = partialSum;
        }
    }
    __syncthreads();

    // Add previous warp's partial sum
    if(warpIdx() > 0) {
        val += warpSums[warpIdx() - 1];
    }

    return val;

}

__global__ void scan_kernel(float* input, float* output, float* partialSums, unsigned int N) {

    unsigned int blockSegment = COARSE_FACTOR*blockIdx.x*blockDim.x;

    // Load data to shared memory
    __shared__ float buffer_s[COARSE_FACTOR*BLOCK_DIM];
    #pragma unroll
    for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
        buffer_s[c*BLOCK_DIM + threadIdx.x] = input[blockSegment + c*BLOCK_DIM + threadIdx.x];
    }
    __syncthreads();

    // Scan thread subsegment
    unsigned int threadSegment = threadIdx.x*COARSE_FACTOR;
    float buffer_r[COARSE_FACTOR];
    buffer_r[0] = buffer_s[threadSegment];
    #pragma unroll
    for(unsigned int c = 1; c < COARSE_FACTOR; ++c) {
        buffer_r[c] = buffer_s[threadSegment + c] + buffer_r[c - 1];
    }

    // Block-wide scan of thread sums
    float threadSum = buffer_r[COARSE_FACTOR - 1];
    threadSum = blockScan(threadSum);

    // Collect thread partial sums
    __shared__ float threadSums[BLOCK_DIM];
    threadSums[threadIdx.x] = threadSum;
    __syncthreads();

    // Add previous thread's partial sums
    float prevThreadPartialSum = (threadIdx.x > 0)?threadSums[threadIdx.x - 1]:0.0f;
    #pragma unroll
    for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
        buffer_s[threadSegment + c] = buffer_r[c] + prevThreadPartialSum;
    }
    __syncthreads();

    // Save block's partial sum
    if(threadIdx.x == BLOCK_DIM - 1) {
        partialSums[blockIdx.x] = buffer_s[COARSE_FACTOR*BLOCK_DIM - 1];
    }

    // Write output
    #pragma unroll
    for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
        output[blockSegment + c*BLOCK_DIM + threadIdx.x] = buffer_s[c*BLOCK_DIM + threadIdx.x];
    }

}

__global__ void add_kernel(float* output, float* partialSums, unsigned int N) {
    unsigned int blockSegment = COARSE_FACTOR*blockIdx.x*blockDim.x;
    if(blockIdx.x > 0) {
        #pragma unroll
        for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
            output[blockSegment + c*BLOCK_DIM + threadIdx.x] += partialSums[blockIdx.x - 1];
        }
    }
}

void scan_gpu_d(float* input_d, float* output_d, unsigned int N) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Configurations
    const unsigned int numThreadsPerBlock = BLOCK_DIM;
    const unsigned int numElementsPerBlock = COARSE_FACTOR*numThreadsPerBlock;
    const unsigned int numBlocks = (N + numElementsPerBlock - 1)/numElementsPerBlock;

    // Allocate partial sums
    cudaEventRecord(start);
    float *partialSums_d;
    cudaMalloc((void**) &partialSums_d, numBlocks*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Partial sums allocation time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    scan_kernel <<< numBlocks, numThreadsPerBlock >>> (input_d, output_d, partialSums_d, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Scan partial sums then add
    if(numBlocks > 1) {

        // Scan partial sums
        scan_gpu_d(partialSums_d, partialSums_d, numBlocks);

        // Add scanned sums
        add_kernel <<< numBlocks, numThreadsPerBlock >>> (output_d, partialSums_d, N);

    }

    // Free memory
    cudaEventRecord(start);
    cudaFree(partialSums_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

