
#define _CUDA_COMPILER_

#include "common.h"

// CUDA kernel: Bottom up 
__global__ void FW_bottomup(int k, int *dist, int n_vertices) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Distance table column
    if(col >= n_vertices)
        return;

    int distIndex = n_vertices * blockIdx.y + col; // Index in dist matrix

    __shared__ int dist_k_col;
    // Distance to intermediate node with column k
    if(threadIdx.x == 0)
        dist_k_col = dist[n_vertices * blockIdx.y + k];
    __syncthreads();
    if(dist_k_col == INF){ // Infinity
        return;
    }

    int dist_k_row = dist[k * n_vertices + col]; // Distance to intermediate node with row k
    if(dist_k_row == INF){ // Infinity
        return;
    }

    // Update if node k is on the shortest path
    int new_distance = dist_k_col + dist_k_row;
    if(new_distance < dist[distIndex])
        dist[distIndex] =  new_distance;
}

cudaError_t call_FW_bottomup(int threads, int k, int *dist, int n_vertices){

    dim3 dimGrid((n_vertices + threads - 1) / threads, n_vertices);
    dim3 dimBlock(threads);
    FW_bottomup<<<dimGrid, dimBlock>>>(k, dist, n_vertices);
    
    cudaError_t err = cudaGetLastError();
    return err;
}
