#define _CUDA_COMPILER_

#include "common.h"

// Basic parallelization 
__global__ void sw_kernel_basic(int* sw, T* rea, T* ref, unsigned int L, unsigned int d) {













}

cudaError_t call_sw_basic(int threads, int* sw, T* rea, T* ref, unsigned int L) {
    for(unsigned int d = 2; d < 2 * L - 1; d++){ // Loop over antidiagonals
        unsigned int numThreads = (d < L) ? (d - 1) : (2 * L - 1 - d); // Total threads per antidiagonal
        unsigned int numBlocks = (numThreads + threads - 1) / threads; // Number of blocks
        // Kernel call
        sw_kernel_basic<<<numBlocks, threads>>>(sw, rea, ref, L, d);
    }
    cudaError_t err = cudaGetLastError();
    return err;
}