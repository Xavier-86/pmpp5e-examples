
#include "common.h"
#include "timer.h"

#define BLOCK_DIM  8

__global__ void potential_kernel(float* Q, float* X, float* Y, float* Z, unsigned int numAtoms, float* V, unsigned int numPoints) {
    unsigned int i = blockIdx.z*blockDim.z + threadIdx.z;
    unsigned int j = blockIdx.y*blockDim.y + threadIdx.y;
    unsigned int k = blockIdx.x*blockDim.x + threadIdx.x;
    if(i < numPoints && j < numPoints && k < numPoints) {
        for(unsigned int atom = 0; atom < numAtoms; ++atom) {
            float q = Q[atom];
            float x = X[atom];
            float y = Y[atom];
            float z = Z[atom];
            float dx = x - k;
            float dy = y - j;
            float dz = z - i;
            V[i*numPoints*numPoints + j*numPoints + k] += q/sqrtf(dx*dx + dy*dy + dz*dz);
        }
    }
}

void potential_gpu(float* Q, float* X, float* Y, float* Z, unsigned int numAtoms, float* V, unsigned int numPoints) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    float *Q_d, *X_d, *Y_d, *Z_d, *V_d;
    cudaMalloc((void**) &Q_d, numAtoms*sizeof(float));
    cudaMalloc((void**) &X_d, numAtoms*sizeof(float));
    cudaMalloc((void**) &Y_d, numAtoms*sizeof(float));
    cudaMalloc((void**) &Z_d, numAtoms*sizeof(float));
    cudaMalloc((void**) &V_d, numPoints*numPoints*numPoints*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(Q_d, Q, numAtoms*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(X_d, X, numAtoms*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(Y_d, Y, numAtoms*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(Z_d, Z, numAtoms*sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    dim3 numThreadsPerBlock(BLOCK_DIM, BLOCK_DIM, BLOCK_DIM);
    dim3 numBlocks((numPoints + BLOCK_DIM - 1)/BLOCK_DIM, (numPoints + BLOCK_DIM - 1)/BLOCK_DIM, (numPoints + BLOCK_DIM - 1)/BLOCK_DIM);
    potential_kernel <<< numBlocks, numThreadsPerBlock >>> (Q_d, X_d, Y_d, Z_d, numAtoms, V_d, numPoints);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(V, V_d, numPoints*numPoints*numPoints*sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(Q_d);
    cudaFree(X_d);
    cudaFree(Y_d);
    cudaFree(Z_d);
    cudaFree(V_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

