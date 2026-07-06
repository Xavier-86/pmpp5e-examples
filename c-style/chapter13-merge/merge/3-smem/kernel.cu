
#include "common.h"
#include "timer.h"

#define COARSE_FACTOR   4
#define BLOCK_DIM       128

__device__ void mergeSequential(float* A, float* B, float* C, unsigned int m, unsigned int n) {
    unsigned int i = 0;
    unsigned int j = 0;
    for(unsigned int k = 0; k < m + n; ++k) {
        if(j == n || i < m && A[i] <= B[j]) {
            C[k] = A[i++];
        } else {
            C[k] = B[j++];
        }
    }
}

__device__ unsigned int coRank(float* A, float* B, unsigned int m, unsigned int n, unsigned int k) {

    // Initialize bounds
    unsigned int iLow = (k > n)?(k - n):0;
    unsigned int iHigh = (k < m)?k:m;

    // Binary search
    while(true) {
        unsigned int i = (iLow + iHigh)/2;
        unsigned int j = k - i;
        if(i > 0 && j < n && A[i - 1] > B[j]) {
            iHigh = i - 1;
        } else if(j > 0 && i < m && B[j - 1] >= A[i]) {
            iLow = i + 1;
        } else {
            return i;
        }
    }

}

__global__ void merge_kernel(float* A, float* B, float* C, unsigned int m, unsigned int n) {

    // Find the block's segments
    unsigned int kBlock = blockIdx.x*blockDim.x*COARSE_FACTOR;
    unsigned int kNextBlock = (blockIdx.x < gridDim.x - 1)?(kBlock + blockDim.x*COARSE_FACTOR):(m + n);
    __shared__ unsigned int iBlock;
    __shared__ unsigned int iNextBlock;
    if(threadIdx.x == 0) {
        iBlock = coRank(A, B, m, n, kBlock);
        iNextBlock = coRank(A, B, m, n, kNextBlock);
    }
    __syncthreads();
    unsigned int jBlock = kBlock - iBlock;
    unsigned int jNextBlock = kNextBlock - iNextBlock;

    // Load block's segments to shared memory
    __shared__ float A_s[COARSE_FACTOR*BLOCK_DIM];
    unsigned int mBlock = iNextBlock - iBlock;
    for(unsigned int i = threadIdx.x; i < mBlock; i += blockDim.x) {
        A_s[i] = A[iBlock + i];
    }
    float* B_s = A_s + mBlock;
    unsigned int nBlock = jNextBlock - jBlock;
    for(unsigned int j = threadIdx.x; j < nBlock; j += blockDim.x) {
        B_s[j] = B[jBlock + j];
    }
    __syncthreads();

    // Merge in shared memory
    __shared__ float C_s[COARSE_FACTOR*BLOCK_DIM];
    unsigned int k = threadIdx.x*COARSE_FACTOR;
    if(k < mBlock + nBlock) {
        unsigned int i = coRank(A_s, B_s, mBlock, nBlock, k);
        unsigned int j = k - i;
        unsigned int kNext = (k + COARSE_FACTOR < mBlock + nBlock)?(k + COARSE_FACTOR):(mBlock + nBlock);
        unsigned int iNext = coRank(A_s, B_s, mBlock, nBlock, kNext);
        unsigned int jNext = kNext - iNext;
        mergeSequential(&A_s[i], &B_s[j], &C_s[k], iNext - i, jNext - j);
    }
    __syncthreads();

    // Write block's segment to global memory
    for(unsigned int k = threadIdx.x; k < mBlock + nBlock; k += blockDim.x) {
        C[kBlock + k] = C_s[k];
    }

}

void merge_gpu(float* A, float* B, float* C, unsigned int m, unsigned int n) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    float *A_d, *B_d, *C_d;
    cudaMalloc((void**) &A_d, m*sizeof(float));
    cudaMalloc((void**) &B_d, n*sizeof(float));
    cudaMalloc((void**) &C_d, (m + n)*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(A_d, A, m*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B, n*sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Vector addition on GPU
    cudaEventRecord(start);
    unsigned int numThreadsPerBlock = BLOCK_DIM;
    unsigned int numElementsPerBlock = COARSE_FACTOR*numThreadsPerBlock;
    unsigned int numBlocks = (m + n + numElementsPerBlock - 1)/numElementsPerBlock;
    merge_kernel <<< numBlocks, BLOCK_DIM >>> (A_d, B_d, C_d, m, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(C, C_d, (m + n)*sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}


