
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
