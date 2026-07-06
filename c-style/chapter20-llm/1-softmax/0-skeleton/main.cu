
#include "common.h"
#include "timer.h"
#include "verify.h"

#include <unistd.h>
#include <thread>
#include <assert.h>

// Params ---------------------------------------------------------------------
struct Params {

    int         device;
    int         n_gpu_threads;
    int         n_gpu_blocks;
    int         n;

    Params(int argc, char **argv) {
        device          = 0;
        n_gpu_threads   = 128;
        n_gpu_blocks    = 1024;
        n               = 1024;
        int opt;
        while((opt = getopt(argc, argv, "he:i:g:w:r:n:")) >= 0) {
            switch(opt) {
            case 'h':
                usage();
                exit(0);
                break;
            case 'e': device          = atoi(optarg); break;
            case 'i': n_gpu_threads   = atoi(optarg); break;
            case 'g': n_gpu_blocks    = atoi(optarg); break;
            case 'n': n               = atoi(optarg); break;
            default:
                fprintf(stderr, "\nUnrecognized option!\n");
                usage();
                exit(0);
            }
        }
        assert(n_gpu_threads > 0 && "Invalid # of device threads!");
        assert(n_gpu_blocks > 0 && "Invalid # of device blocks!");
    }

    void usage() {
        fprintf(stderr,
                "\nUsage:  ./fa [options]"
                "\n"
                "\nGeneral options:"
                "\n    -h        help"
                "\n    -e <E>    CUDA device ID (default=0)"
                "\n    -i <I>    # of device threads per block (default=128)"
                "\n    -g <G>    # of device blocks (default=8)"
                "\n    -n <N>    Sequence length (N)"
                "\n"
                "\n");
    }
};

// Input Data -----------------------------------------------------------------
void generate_matrices(float* Q, float* K, float* V, int size) {

    // Initalize the memory
    srand(time(NULL));
    for(int i = 0; i < size; i++) {
        float value = (float)rand() / RAND_MAX;
        Q[i] = value;
    }
    srand(time(NULL));
    for(int i = 0; i < size; i++) {
        float value = (float)rand() / RAND_MAX;
        K[i] = value;
    }
    srand(time(NULL));
    for(int i = 0; i < size; i++) {
        float value = (float)rand() / RAND_MAX;
        V[i] = value;
    }
#if PRINT_ALL
    for(int i = 0; i < size; i++) {
        printf("%.1f\t", Q[i]);
    }
    printf("\n");
#endif
}

// Main ------------------------------------------------------------------------------------------
int main(int argc, char **argv) {

    const Params p(argc, argv);
    Timer        timer;
    cudaError_t  cudaStatus;

    // Allocate
    int N = p.n; 

    timer.start("Allocation");
    float * Q = (float *)malloc(sizeof(float) * N * d);
    float * K = (float *)malloc(sizeof(float) * N * d);
    float * V = (float *)malloc(sizeof(float) * N * d);
    float * O = (float *)malloc(sizeof(float) * N * d);
    float * L = (float *)malloc(sizeof(float) * N);
    float * S = (float *)malloc(sizeof(float) * N * N);
    ALLOC_ERR(Q, K, V, O);
    float *d_Q, *d_K, *d_V, *d_O, *d_L, *d_S;
    cudaStatus = cudaMalloc(&d_Q, N * d * sizeof(float));
    cudaStatus = cudaMalloc(&d_K, N * d * sizeof(float));
    cudaStatus = cudaMalloc(&d_V, N * d * sizeof(float));
    cudaStatus = cudaMalloc(&d_S, N * N * sizeof(float));
    cudaStatus = cudaMalloc(&d_O, N * d * sizeof(float));
    cudaStatus = cudaMalloc(&d_L, N * sizeof(float));
    CUDA_ERR();
    cudaDeviceSynchronize();
    timer.stop("Allocation");

    // Initialize
    timer.start("Initialization");
    generate_matrices(Q, K, V, N * d);
    cudaDeviceSynchronize();
    timer.stop("Initialization");
    timer.print("Initialization", 1);

    // Copy To Device
    timer.start("Copy To Device");
    cudaStatus = cudaMemcpy(d_Q, Q, sizeof(float) * N * d, cudaMemcpyHostToDevice);
    cudaStatus = cudaMemcpy(d_K, K, sizeof(float) * N * d, cudaMemcpyHostToDevice);
    cudaStatus = cudaMemcpy(d_V, V, sizeof(float) * N * d, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    timer.stop("Copy To Device");

    timer.start("Kernel");

    cudaStatus = llm_forward_baseline(d_S, d_O, d_L, d_Q, d_K, d_V, N, d);

    cudaDeviceSynchronize();
    CUDA_ERR();
    timer.stop("Kernel");

    // Copy back
    timer.start("Copy Back");
    cudaStatus = cudaMemcpy(O, d_O, sizeof(float) * N * d, cudaMemcpyDeviceToHost);
    cudaStatus = cudaMemcpy(L, d_L, sizeof(float) * N, cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    CUDA_ERR();
    timer.stop("Copy Back");

    timer.print("Allocation", 1, BLUE);
    timer.print("Copy To Device", 1, CYAN);
    timer.print("Kernel", 1, MAGENTA);
    timer.print("Copy Back", 1, CYAN);

#if PRINT_ALL
    printf("-----------------------------------\n");
    for(int i = 0; i < N; i++) {
        for(int j = 0; j < d; j++) {
            printf("%.2f\t", O[i * d + j]);
        }
        printf("\n");
    }
    printf("\n");
    printf("-----------------------------------\n");
    for(int i = 0; i < N; i++) {
        for(int j = 0; j < d; j++) {
        printf("%.2f\t", L[j]);
    }
    printf("\n");
    printf("-----------------------------------\n");
    for(int j = 0; j < N; j++) {
        printf("%.2f\t", L[j]);
    }
    printf("\n");
#endif

    // Verify answer (compare GPU results against CPU baseline)
    verify(O, Q, K, V, L, N, d);

    // Free memory
    timer.start("Deallocation");
    free(Q);
    free(K);
    free(V);
    free(O);
    free(L);
    free(S);
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
    cudaFree(d_L);
    cudaFree(d_S);
    timer.stop("Deallocation");
    timer.print("Deallocation", 1, BLUE);

    // Release timers
    timer.release("Allocation");
    timer.release("Initialization");
    timer.release("Copy To Device");
    timer.release("Kernel");
    timer.release("Copy Back");
    timer.release("Deallocation");

    printSuccess("Test Passed");
    return 0;
}
