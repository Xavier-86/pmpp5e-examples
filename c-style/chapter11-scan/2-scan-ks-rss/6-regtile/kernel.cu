
#include "common.h"
#include "timer.h"

#define SCAN_BLOCK_DIM 1024
#define REDUCE_BLOCK_DIM (SCAN_BLOCK_DIM/2)

#define WARP_SIZE 32
#define NUM_WARPS (SCAN_BLOCK_DIM/WARP_SIZE)

#define COARSE_FACTOR 4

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
    __shared__ float buffer_s[COARSE_FACTOR*SCAN_BLOCK_DIM];
    #pragma unroll
    for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
        buffer_s[c*SCAN_BLOCK_DIM + threadIdx.x] = input[blockSegment + c*SCAN_BLOCK_DIM + threadIdx.x];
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
    __shared__ float threadSums[SCAN_BLOCK_DIM];
    threadSums[threadIdx.x] = threadSum;
    __syncthreads();

    // Add previous thread's partial sums
    if(threadIdx.x > 0) {
        float prevThreadPartialSum = threadSums[threadIdx.x - 1];
        #pragma unroll
        for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
            buffer_r[c] += prevThreadPartialSum;
        }
    }

    // Add previous block's partial sums
    float prevBlockPartialSum = (blockIdx.x > 0)?partialSums[blockIdx.x - 1]:0.0f;
    #pragma unroll
    for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
        buffer_s[threadSegment + c] = buffer_r[c] + prevBlockPartialSum;
    }
    __syncthreads();

    // Write output
    #pragma unroll
    for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
        output[blockSegment + c*SCAN_BLOCK_DIM + threadIdx.x] = buffer_s[c*SCAN_BLOCK_DIM + threadIdx.x];
    }

}

__device__ __inline__ float warp_reduce(float val) {
    float partialSum = val;
    for(unsigned int stride = WARP_SIZE/2; stride > 0; stride /= 2) {
        partialSum += __shfl_down_sync(0xffffffff, partialSum, stride);
    }
    return partialSum;
}

__global__ void reduce_kernel(float* input, float* partialSums, unsigned int N) {

    unsigned int segment = COARSE_FACTOR*2*blockDim.x*blockIdx.x;
    unsigned int i = segment + threadIdx.x;

    // Load data to registers
    float partialSum = 0.0f;
    for(unsigned int tile = 0; tile < COARSE_FACTOR*2; ++tile) {
        partialSum += input[i + tile*REDUCE_BLOCK_DIM];
    }

    // Reduction tree with shuffle instructions
    partialSum = warp_reduce(partialSum);

    // Combine partial sums in shared memory
    __shared__ float partialSums_s[REDUCE_BLOCK_DIM/WARP_SIZE];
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
            partialSums[blockIdx.x] = partialSum;
        }

    }

}

void scan_gpu_d(float* input_d, float* output_d, unsigned int N) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Configurations
    const unsigned int numThreadsPerBlockScan = SCAN_BLOCK_DIM;
    const unsigned int numThreadsPerBlockReduce = REDUCE_BLOCK_DIM;
    const unsigned int numElementsPerBlock = COARSE_FACTOR*numThreadsPerBlockScan;
    const unsigned int numBlocks = (N + numElementsPerBlock - 1)/numElementsPerBlock;

    float *partialSums_d;

    // Scan partial sums if needed
    if(numBlocks > 1) {

        // Allocate partial sums
        cudaEventRecord(start);
        cudaMalloc((void**) &partialSums_d, numBlocks*sizeof(float));
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&elapsedTime, start, stop);
        printf("Partial sums allocation time: %.3f ms\n", elapsedTime);

        // Call reduce kernel to calculate partial sums
        cudaEventRecord(start);
        reduce_kernel <<< numBlocks, numThreadsPerBlockReduce >>> (input_d, partialSums_d, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&elapsedTime, start, stop);
        printf("\033[1;32mReduce kernel time: %.3f ms\033[0m\n", elapsedTime);

        // Scan partial sums
        scan_gpu_d(partialSums_d, partialSums_d, numBlocks);

    }

    // Call scan kernel
    cudaEventRecord(start);
    scan_kernel <<< numBlocks, numThreadsPerBlockScan >>> (input_d, output_d, partialSums_d, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mScan kernel time: %.3f ms\033[0m\n", elapsedTime);

    // Free memory
    cudaEventRecord(start);
    if(numBlocks > 1) {
        cudaFree(partialSums_d);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

