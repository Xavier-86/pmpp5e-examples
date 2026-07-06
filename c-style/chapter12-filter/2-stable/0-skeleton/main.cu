
#include "common.h"
#include "timer.h"

unsigned int filter_cpu(unsigned int* input, unsigned int* output, unsigned int N) {
    unsigned int j = 0;
    for(unsigned int i = 0; i < N; ++i) {
        unsigned int val = input[i];
        if(cond(val)) {
            output[j++] = val;
        }
    }
    return j;
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int N = (argc > 2)?(atoi(argv[2])):(1 << 22);
    unsigned int* input = (unsigned int*) malloc(N*sizeof(unsigned int));
    unsigned int* output_cpu = (unsigned int*) malloc(N*sizeof(unsigned int));
    unsigned int* output_gpu = (unsigned int*) malloc(N*sizeof(unsigned int));
    for (unsigned int i = 0; i < N; ++i) {
        input[i] = rand()%1024;
    }

    // Compute on CPU
    startTime(&timer);
    unsigned int outputSize_cpu = filter_cpu(input, output_cpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    unsigned int outputSize_gpu = filter_gpu(input, output_gpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    if(outputSize_cpu != outputSize_gpu) {
        printf("Mismatch (CPU filtered %u elements, GPU filtered %u elements)\n", outputSize_cpu, outputSize_gpu);
        exit(0);
    } else {
        for(unsigned int i = 0; i < N; ++i) {
            if(output_cpu[i] != output_gpu[i]) {
                printf("Mismatch at element %u (CPU value: %u, GPU value: %u)\n", i, output_cpu[i], output_gpu[i]);
                exit(0);
            }
        }
    }

    // Free memory
    free(input);
    free(output_cpu);
    free(output_gpu);

    return 0;

}

