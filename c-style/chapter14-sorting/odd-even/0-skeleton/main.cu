
#include "common.h"
#include "timer.h"

void sort_cpu(unsigned int* data, unsigned int N) {

    unsigned int hasChanged;
    do {

        hasChanged = 0;

        for(unsigned int i = 0; i < N - 1; i += 2) {
            if(data[i] > data[i + 1]) {
                unsigned int tmp = data[i];
                data[i] = data[i + 1];
                data[i + 1] = tmp;
                hasChanged = 1;
            }
        }

        for(unsigned int i = 1; i < N - 1; i += 2) {
            if(data[i] > data[i + 1]) {
                unsigned int tmp = data[i];
                data[i] = data[i + 1];
                data[i + 1] = tmp;
                hasChanged = 1;
            }
        }

    } while(hasChanged);

}

void sort_gpu(unsigned int* data, unsigned int N) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate memory
    cudaEventRecord(start);
    unsigned int *data_d;
    cudaMalloc((void**) &data_d, N*sizeof(unsigned int));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(data_d, data, N*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Compute on GPU
    sort_gpu_d(data_d, N);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(data, data_d, N*sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free memory
    cudaEventRecord(start);
    cudaFree(data_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int N = (argc > 1)?(atoi(argv[1])):(1 << 15);
    unsigned int* data_cpu = (unsigned int*) malloc(N*sizeof(unsigned int));
    unsigned int* data_gpu = (unsigned int*) malloc(N*sizeof(unsigned int));
    for(unsigned int i = 0; i < N; ++i) {
        data_cpu[i] = data_gpu[i] = rand();
    }

    // Compute on CPU
    startTime(&timer);
    sort_cpu(data_cpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    sort_gpu(data_gpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int i = 0; i < N; ++i) {
        if(data_cpu[i] != data_gpu[i]) {
            printf("Mismatch detected at index %u (CPU result = %e, GPU result = %e)\n", i, data_cpu[i], data_gpu[i]);
            exit(0);
        }
    }

    // Free memory
    free(data_cpu);
    free(data_gpu);

    return 0;

}

