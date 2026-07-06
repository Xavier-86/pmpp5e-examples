
#include "common.h"
#include "timer.h"

__global__ void sort_kernel(unsigned int* data, unsigned int* hasChanged, unsigned int N, unsigned int isOddStep) {
    unsigned int i = 2*(blockIdx.x*blockDim.x + threadIdx.x) + (isOddStep ? 1 : 0);
    if(i < N - 1) {
        if(data[i] > data[i + 1]) {
            unsigned int tmp = data[i];
            data[i] = data[i + 1];
            data[i + 1] = tmp;
            *hasChanged = 1;
        }
    }
}

void sort_gpu_d(unsigned int* data_d, unsigned int N) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate flag
    cudaEventRecord(start);
    unsigned int *hasChanged_d;
    cudaMalloc((void**) &hasChanged_d, sizeof(unsigned int));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Flag allocation time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    const unsigned int numThreadsPerBlock = 1024;
    const unsigned int numElementsPerBlock = 2*numThreadsPerBlock;
    const unsigned int numBlocks = (N + numElementsPerBlock - 1)/numElementsPerBlock;
    unsigned int hasChanged;
    do {
        cudaMemset(hasChanged_d, 0, sizeof(unsigned int));
        sort_kernel <<< numBlocks, numThreadsPerBlock >>> (data_d, hasChanged_d, N, 0);
        sort_kernel <<< numBlocks, numThreadsPerBlock >>> (data_d, hasChanged_d, N, 1);
        cudaMemcpy(&hasChanged, hasChanged_d, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    } while(hasChanged);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Free memory
    cudaEventRecord(start);
    cudaFree(hasChanged_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Flag deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

