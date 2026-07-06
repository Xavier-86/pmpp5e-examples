
#include "common.h"
#include "timer.h"

#define TILE_DIM 32

void mm_cpu(float* A, float* B, float* C, unsigned int N) {
    for(unsigned int rowTile = 0; rowTile < N/TILE_DIM; ++rowTile) {
        for(unsigned int colTile = 0; colTile < N/TILE_DIM; ++colTile) {
            for(unsigned int iTile = 0; iTile < N/TILE_DIM; ++iTile) {
                for (unsigned int row = rowTile*TILE_DIM; row < (rowTile + 1)*TILE_DIM; ++row) {
                    for (unsigned int col = colTile*TILE_DIM; col < (colTile + 1)*TILE_DIM; ++col) {
                        float sum = 0.0f;
                        for(unsigned int i = iTile*TILE_DIM; i < (iTile + 1)*TILE_DIM; ++i) {
                            sum += A[row*N + i]*B[i*N + col];
                        }
                        if(iTile == 0) {
                            C[row*N + col] = sum;
                        } else {
                            C[row*N + col] += sum;
                        }
                    }
                }
            }
        }
    }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int N = (argc > 1)?(atoi(argv[1])):512;
    float* A = (float*) malloc(N*N*sizeof(float));
    float* B = (float*) malloc(N*N*sizeof(float));
    float* C_cpu = (float*) malloc(N*N*sizeof(float));
    float* C_gpu = (float*) malloc(N*N*sizeof(float));
    for (unsigned int row = 0; row < N; ++row) {
        for (unsigned int col = 0; col < N; ++col) {
            A[row*N + col] = 1.0*rand()/RAND_MAX;
        }
    }
    for (unsigned int row = 0; row < N; ++row) {
        for (unsigned int col = 0; col < N; ++col) {
            B[row*N + col] = 1.0*rand()/RAND_MAX;
        }
    }

    // Compute on CPU
    startTime(&timer);
    mm_cpu(A, B, C_cpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    mm_gpu(A, B, C_gpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for (unsigned int row = 0; row < N; ++row) {
        for (unsigned int col = 0; col < N; ++col) {
            float diff = (C_cpu[row*N + col] - C_gpu[row*N + col])/C_cpu[row*N + col];
            const float tolerance = 0.00001;
            if(diff > tolerance || diff < -tolerance) {
                printf("Mismatch at row %u, col %u (CPU result = %e, GPU result = %e)\n", row, col, C_cpu[row*N + col], C_gpu[row*N + col]);
                exit(0);
            }
        }
    }

    // Free memory
    free(A);
    free(B);
    free(C_cpu);
    free(C_gpu);

    return 0;

}

