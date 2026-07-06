
#include "common.h"
#include "timer.h"

#include <cuda/atomic>

__global__ void spmv_coo_kernel(COOMatrix cooMatrix, float* inVector, float* outVector) {
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i < cooMatrix.numNonzeros) {
        unsigned int row = cooMatrix.rowIdxs[i];
        unsigned int col = cooMatrix.colIdxs[i];
        float value = cooMatrix.values[i];
        cuda::atomic_ref<float, cuda::thread_scope_device> out_ref(outVector[row]);
        out_ref.fetch_add(inVector[col]*value, cuda::memory_order_relaxed);
    }
}

void spmv_coo_gpu(COOMatrix cooMatrix, float* inVector, float* outVector) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    COOMatrix cooMatrix_d;
    cooMatrix_d.numRows = cooMatrix.numRows;
    cooMatrix_d.numCols = cooMatrix.numCols;
    cooMatrix_d.numNonzeros = cooMatrix.numNonzeros;
    cudaMalloc((void**) &cooMatrix_d.rowIdxs, cooMatrix_d.numNonzeros*sizeof(unsigned int));
    cudaMalloc((void**) &cooMatrix_d.colIdxs, cooMatrix_d.numNonzeros*sizeof(unsigned int));
    cudaMalloc((void**) &cooMatrix_d.values, cooMatrix_d.numNonzeros*sizeof(float));
    float* inVector_d;
    cudaMalloc((void**) &inVector_d, cooMatrix_d.numCols*sizeof(float));
    float* outVector_d;
    cudaMalloc((void**) &outVector_d, cooMatrix_d.numRows*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(cooMatrix_d.rowIdxs, cooMatrix.rowIdxs, cooMatrix_d.numNonzeros*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(cooMatrix_d.colIdxs, cooMatrix.colIdxs, cooMatrix_d.numNonzeros*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(cooMatrix_d.values, cooMatrix.values, cooMatrix_d.numNonzeros*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(inVector_d, inVector, cooMatrix_d.numCols*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(outVector_d, 0, cooMatrix_d.numRows*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    unsigned int numThreadsPerBlock = 1024;
    unsigned int numBlocks = (cooMatrix_d.numNonzeros + numThreadsPerBlock - 1)/numThreadsPerBlock;
    spmv_coo_kernel <<< numBlocks, numThreadsPerBlock >>> (cooMatrix_d, inVector_d, outVector_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(outVector, outVector_d, cooMatrix_d.numRows*sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(cooMatrix_d.rowIdxs);
    cudaFree(cooMatrix_d.colIdxs);
    cudaFree(cooMatrix_d.values);
    cudaFree(inVector_d);
    cudaFree(outVector_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

