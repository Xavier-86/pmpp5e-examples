
#include "common.h"
#include "timer.h"

#include <cuda/atomic>

__global__ void spmv_csc_kernel(CSCMatrix cscMatrix, float* inVector, float* outVector) {
    unsigned int col = blockIdx.x*blockDim.x + threadIdx.x;
    if(col < cscMatrix.numCols) {
        float inValue = inVector[col];
        for(unsigned int i = cscMatrix.colPtrs[col]; i < cscMatrix.colPtrs[col + 1]; ++i) {
            unsigned int row = cscMatrix.rowIdxs[i];
            float value = cscMatrix.values[i];
            cuda::atomic_ref<float, cuda::thread_scope_device> out_ref(outVector[row]);
            out_ref.fetch_add(inValue*value, cuda::memory_order_relaxed);
        }
    }
}

void spmv_csc_gpu(CSCMatrix cscMatrix, float* inVector, float* outVector) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    CSCMatrix cscMatrix_d;
    cscMatrix_d.numRows = cscMatrix.numRows;
    cscMatrix_d.numCols = cscMatrix.numCols;
    cscMatrix_d.numNonzeros = cscMatrix.numNonzeros;
    cudaMalloc((void**) &cscMatrix_d.colPtrs, (cscMatrix_d.numCols + 1)*sizeof(unsigned int));
    cudaMalloc((void**) &cscMatrix_d.rowIdxs, cscMatrix_d.numNonzeros*sizeof(unsigned int));
    cudaMalloc((void**) &cscMatrix_d.values, cscMatrix_d.numNonzeros*sizeof(float));
    float* inVector_d;
    cudaMalloc((void**) &inVector_d, cscMatrix_d.numCols*sizeof(float));
    float* outVector_d;
    cudaMalloc((void**) &outVector_d, cscMatrix_d.numRows*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(cscMatrix_d.colPtrs, cscMatrix.colPtrs, (cscMatrix_d.numCols + 1)*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(cscMatrix_d.rowIdxs, cscMatrix.rowIdxs, cscMatrix_d.numNonzeros*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(cscMatrix_d.values, cscMatrix.values, cscMatrix_d.numNonzeros*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(inVector_d, inVector, cscMatrix_d.numCols*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(outVector_d, 0, cscMatrix_d.numRows*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    unsigned int numThreadsPerBlock = 1024;
    unsigned int numBlocks = (cscMatrix_d.numCols + numThreadsPerBlock - 1)/numThreadsPerBlock;
    spmv_csc_kernel <<< numBlocks, numThreadsPerBlock >>> (cscMatrix_d, inVector_d, outVector_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(outVector, outVector_d, cscMatrix_d.numRows*sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(cscMatrix_d.colPtrs);
    cudaFree(cscMatrix_d.rowIdxs);
    cudaFree(cscMatrix_d.values);
    cudaFree(inVector_d);
    cudaFree(outVector_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

