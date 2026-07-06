#define _CUDA_COMPILER_

#include "common.h"

// Basic parallelization 
__global__ void sw_kernel_basic(int* sw, T* rea, T* ref, unsigned int L, unsigned int d) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x; // Global thread index
    int q = (d < L) ? (tid + 1) : (d - (L - 1) + tid);	// Column in global memory
    int r = d - q;	// Row in global memory
    if(q >= 1 && q < L && r >= 1 && r < L){ // Bound checking
        // Predecessors in the previous two antidiagonals
        int n = sw[(r - 1) * L + q];
        int w = sw[r * L + q - 1];
        int nw = sw[(r - 1) * L + q - 1];
        // Similarity score
        int subs_val = (rea[r-1] == ref[q-1]) ? MATCH : MISMATCH;
        // Obtain maximum and store in scoring matrix in global memory
        sw[r * L + q] = max4(0, nw + subs_val, w + DELETION, n + INSERTION);
	}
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