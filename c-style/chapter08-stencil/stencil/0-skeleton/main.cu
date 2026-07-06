
#include "common.h"
#include "timer.h"

void stencil_cpu(float* in, float* out, unsigned int N) {
    for(unsigned int i = 1; i < N - 1; ++i) {
        for(unsigned int j = 1; j < N - 1; ++j) {
            for(unsigned int k = 1; k < N - 1; ++k) {
                out[i*N*N + j*N + k] = C0*in[i*N*N + j*N + k]
                                     + C1*in[i*N*N + j*N + (k - 1)]
                                     + C2*in[i*N*N + j*N + (k + 1)]
                                     + C3*in[i*N*N + (j - 1)*N + k]
                                     + C4*in[i*N*N + (j + 1)*N + k]
                                     + C5*in[(i - 1)*N*N + j*N + k]
                                     + C6*in[(i + 1)*N*N + j*N + k];
            }
        }
    }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int N = (argc > 1)?(atoi(argv[1])):512;
    float* in = (float*) malloc(N*N*N*sizeof(float));
    float* out_cpu = (float*) malloc(N*N*N*sizeof(float));
    float* out_gpu = (float*) malloc(N*N*N*sizeof(float));
    for(unsigned int i = 0; i < N; ++i) {
        for(unsigned int j = 0; j < N; ++j) {
            for(unsigned int k = 0; k < N; ++k) {
                in[i*N*N + j*N + k] = rand()*100.0/RAND_MAX;
            }
        }
    }

    // Compute on CPU
    startTime(&timer);
    stencil_cpu(in, out_cpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    stencil_gpu(in, out_gpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for (unsigned int i = 1; i < N - 1; ++i) {
        for (unsigned int j = 1; j < N - 1; ++j) {
            for (unsigned int k = 1; k < N - 1; ++k) {
                float diff = (out_cpu[i*N*N + j*N + k] - out_gpu[i*N*N + j*N + k])/out_cpu[i*N*N + j*N + k];
                const float tolerance = 0.0001;
                if(diff > tolerance || diff < -tolerance) {
                    printf("Mismatch at i = %u, j = %u, k = %u (CPU result = %e, GPU result = %e)\n", i, j, k, out_cpu[i*N*N + j*N + k], out_gpu[i*N*N + j*N + k]);
                    exit(0);
                }
            }
        }
    }

    // Free memory
    free(in);
    free(out_cpu);
    free(out_gpu);

    return 0;

}

