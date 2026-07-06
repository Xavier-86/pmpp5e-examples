
#include "common.h"
#include "timer.h"

#include <cuda/atomic>

#define BLOCK_DIM 1024

__global__ void potential_kernel(float* Q, float* X, float* Y, float* Z, unsigned int numAtoms, float* V, unsigned int numPoints) {
    unsigned int atom = blockIdx.x*blockDim.x + threadIdx.x;
    if(atom < numAtoms) {
        float q = Q[atom];
        float x = X[atom];
        float y = Y[atom];
        float z = Z[atom];
        for(unsigned int i = 0; i < numPoints; ++i) {
            float dz = z - i;
            float dz2 = dz*dz;
            for(unsigned int j = 0; j < numPoints; ++j) {
                float dy = y - j;
                float dy2 = dy*dy;
                float dy2dz2 = dz2 + dy2;
                for(unsigned int k = 0; k < numPoints; ++k) {
                    float dx = x - k;
                    cuda::atomic_ref<float, cuda::thread_scope_device> V_ref(V[i*numPoints*numPoints + j*numPoints + k]);
                    V_ref.fetch_add(q/sqrtf(dx*dx + dy2dz2), cuda::memory_order_relaxed);
                }
            }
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
    dim3 numThreadsPerBlock = BLOCK_DIM;
    dim3 numBlocks = (numAtoms + BLOCK_DIM - 1)/BLOCK_DIM;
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

