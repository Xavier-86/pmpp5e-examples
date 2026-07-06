
#include "common.h"
#include "timer.h"

__global__ void spmv_ell_kernel(ELLMatrix ellMatrix, float* inVector, float* outVector) {
    unsigned int row = blockIdx.x*blockDim.x + threadIdx.x;
    if(row < ellMatrix.numRows) {
        float sum = 0.0f;
        for(unsigned int nnzIdx = 0; nnzIdx < ellMatrix.nnzPerRow[row]; ++nnzIdx) {
            unsigned int i = nnzIdx*ellMatrix.numRows + row;
            unsigned int col = ellMatrix.colIdxs[i];
            float value = ellMatrix.values[i];
            sum += inVector[col]*value;
        }
        outVector[row] = sum;
    }
}

void spmv_ell_gpu(ELLMatrix ellMatrix, float* inVector, float* outVector) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    ELLMatrix ellMatrix_d;
    ellMatrix_d.numRows = ellMatrix.numRows;
    ellMatrix_d.numCols = ellMatrix.numCols;
    ellMatrix_d.maxNNZPerRow = ellMatrix.maxNNZPerRow;
    cudaMalloc((void**) &ellMatrix_d.nnzPerRow, ellMatrix_d.numRows*sizeof(unsigned int));
    cudaMalloc((void**) &ellMatrix_d.colIdxs, ellMatrix_d.numRows*ellMatrix_d.maxNNZPerRow*sizeof(unsigned int));
    cudaMalloc((void**) &ellMatrix_d.values, ellMatrix_d.numRows*ellMatrix_d.maxNNZPerRow*sizeof(float));
    float* inVector_d;
    cudaMalloc((void**) &inVector_d, ellMatrix_d.numCols*sizeof(float));
    float* outVector_d;
    cudaMalloc((void**) &outVector_d, ellMatrix_d.numRows*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(ellMatrix_d.nnzPerRow, ellMatrix.nnzPerRow, ellMatrix_d.numRows*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(ellMatrix_d.colIdxs, ellMatrix.colIdxs, ellMatrix_d.numRows*ellMatrix_d.maxNNZPerRow*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(ellMatrix_d.values, ellMatrix.values, ellMatrix_d.numRows*ellMatrix_d.maxNNZPerRow*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(inVector_d, inVector, ellMatrix_d.numCols*sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    unsigned int numThreadsPerBlock = 1024;
    unsigned int numBlocks = (ellMatrix_d.numRows + numThreadsPerBlock - 1)/numThreadsPerBlock;
    spmv_ell_kernel <<< numBlocks, numThreadsPerBlock >>> (ellMatrix_d, inVector_d, outVector_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(outVector, outVector_d, ellMatrix_d.numRows*sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(ellMatrix_d.nnzPerRow);
    cudaFree(ellMatrix_d.colIdxs);
    cudaFree(ellMatrix_d.values);
    cudaFree(inVector_d);
    cudaFree(outVector_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

