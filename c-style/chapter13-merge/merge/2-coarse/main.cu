
#include "common.h"
#include "timer.h"

void merge_cpu(float* A, float* B, float* C, unsigned int m, unsigned int n) {
    unsigned int i = 0;
    unsigned int j = 0;
    for(unsigned int k = 0; k < m + n; ++k) {
        if(j == n || i < m && A[i] <= B[j]) {
            C[k] = A[i++];
        } else {
            C[k] = B[j++];
        }
    }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int m = (argc > 1)?(atoi(argv[1])):(2500000);
    unsigned int n = (argc > 2)?(atoi(argv[2])):(1500000);
    float* A = (float*) malloc(m*sizeof(float));
    float* B = (float*) malloc(n*sizeof(float));
    float* C_cpu = (float*) malloc((m + n)*sizeof(float));
    float* C_gpu = (float*) malloc((m + n)*sizeof(float));
    for (unsigned int i = 0; i < m; ++i) {
        A[i] = i*1.1f;
    }
    for (unsigned int j = 0; j < n; ++j) {
        B[j] = j*1.4f;
    }

    // Vector addition on CPU
    startTime(&timer);
    merge_cpu(A, B, C_cpu, m, n);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Vector addition on GPU
    startTime(&timer);
    merge_gpu(A, B, C_gpu, m, n);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int k = 0; k < m + n; ++k) {
        float diff = (C_cpu[k] - C_gpu[k])/C_cpu[k];
        const float tolerance = 0.00001;
        if(diff > tolerance || diff < -tolerance) {
            printf("Mismatch detected at index %u (CPU result = %e, GPU result = %e)\n", k, C_cpu[k], C_gpu[k]);
            exit(0);
        }
    }

    // Free memory
    free(A);
    free(B);
    free(C_cpu);
    free(C_gpu);

    return 0;

}

