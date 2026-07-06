
#define _CUDA_COMPILER_

#include "common.h"
#include <cub/cub.cuh>

#define BLOCK_SIZE 256
#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 16

__global__ void matrixmul_kernel(float* A, float* B, float* C, int m, int n, int k, float alpha, float beta, bool trans) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; i++) {
            if (!trans) sum += A[row * k + i] * B[i * n + col];
            else sum += A[row * k + i] * B[col * k + i]; // Transposing B
        }
        C[row * n + col] = sum * alpha + beta;
    }
}

__global__ void softmax_kernel(float* S, float* D, float* P, int N) {
    typedef cub::BlockReduce<float, BLOCK_SIZE> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    __shared__ float max_or_sum;

    float* S_row = &S[blockIdx.x * N];

    float max_val_thread = NEG_INFINITY;
    for(int idx = threadIdx.x; idx <= blockIdx.x; idx += blockDim.x){
        if(S_row[idx] > max_val_thread) max_val_thread = S_row[idx];
    }
    __syncthreads();
    float max_val_row = BlockReduce(temp_storage).Reduce(max_val_thread, cub::Max());
    if(threadIdx.x == 0) max_or_sum = max_val_row;
    __syncthreads();
    max_val_row = max_or_sum;

    float sum_thread = 0.f;
    for(int idx = threadIdx.x; idx <= blockIdx.x; idx += blockDim.x){
        sum_thread += exp(S_row[idx] - max_val_row);
    }
    __syncthreads();
    float sum_row = BlockReduce(temp_storage).Reduce(sum_thread, cub::Sum());
    if(threadIdx.x == 0) max_or_sum = sum_row;
    __syncthreads();
    sum_row = max_or_sum;

    for(int idx = threadIdx.x; idx < N; idx += blockDim.x)
        P[blockIdx.x * N + idx] = idx <= blockIdx.x ? exp(S_row[idx] - max_val_row) / sum_row : 0;

    if(threadIdx.x == 0) D[blockIdx.x] = sum_row;
}

cudaError_t llm_forward_baseline(float* S, float* O, float* L, float* Q, float* K, float* V, int N, int d) {

    const float softmax_scale = 1.0 / sqrt(d);

    dim3 block_size_mm(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid_size_mm1((N + block_size_mm.x - 1) / block_size_mm.x, (N + block_size_mm.y - 1) / block_size_mm.y);
    float alpha = softmax_scale; //1.0f;  // Scaling factor for matrix A
    const float beta = 0.0f;   // Scaling factor for matrix C

    matrixmul_kernel<<<grid_size_mm1, block_size_mm>>>(Q, K, S, N, N, d, alpha, beta, true);

    dim3 block_size_softm(BLOCK_SIZE);
    dim3 grid_size_softm(N);
    softmax_kernel<<<grid_size_softm, block_size_softm>>>(S, L, S, N);

    alpha = 1.0f;  // Scaling factor for matrix A
    dim3 grid_size_mm2((d + block_size_mm.x - 1) / block_size_mm.x, (N + block_size_mm.y - 1) / block_size_mm.y);
    matrixmul_kernel<<<grid_size_mm2, block_size_mm>>>(S, V, O, N, d, N, alpha, beta, false);

    cudaError_t err = cudaGetLastError(); 
    return err;
}
