
#define _CUDA_COMPILER_

#include "common.h"

// CUDA kernel: Bottom up 
__global__ void FW_bottomup(int k, int *dist, int n_vertices) {
























}

cudaError_t call_FW_bottomup(int threads, int k, int *dist, int n_vertices){

    dim3 dimGrid((n_vertices + threads - 1) / threads, n_vertices);
    dim3 dimBlock(threads);
    FW_bottomup<<<dimGrid, dimBlock>>>(k, dist, n_vertices);
    
    cudaError_t err = cudaGetLastError();
    return err;
}
