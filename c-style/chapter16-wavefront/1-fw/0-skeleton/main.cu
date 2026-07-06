#include "common.h"
#include "timer.h"
#include "verify.h"

#include <unistd.h>
#include <thread>
#include <assert.h>
#include <cstring>

// Params ---------------------------------------------------------------------
struct Params {

    int         device;
    int         n_gpu_threads;
    int         n_gpu_blocks;
    int         n_vertices;

    Params(int argc, char **argv) {
        device          = 0;
        n_gpu_threads   = 128;
        n_gpu_blocks    = 1024;
        n_vertices          = 1000;
        int opt;
        while((opt = getopt(argc, argv, "hd:i:g:n:")) >= 0) {
            switch(opt) {
            case 'h':
                usage();
                exit(0);
                break;
            case 'd': device          = atoi(optarg); break;
            case 'i': n_gpu_threads    = atoi(optarg); break;
            case 'g': n_gpu_blocks   = atoi(optarg); break;
            case 'n': n_vertices          = atoi(optarg); break;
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
                "\nUsage:  ./fw [options]"
                "\n"
                "\nGeneral options:"
                "\n    -h        help"
                "\n    -d <D>    CUDA device ID (default=0)"
                "\n    -i <I>    # of device threads per block (default=128)"
                "\n    -g <G>    # of device blocks (default=8)"
                "\n"
                "\nBenchmark-specific options:"
                "\n    -n <N>    number of graph nodes (default=1000)"
                "\n");
    }
};

// Input Data -----------------------------------------------------------------
void generate_dist(int *&h_dist, int n_vertices) {
    printf("Number of nodes = %d\n", n_vertices);
    // initalize the memory: Nodes
    srand(time(NULL));
    for(int i = 0; i < n_vertices; i++) {
        for(int j = 0; j < n_vertices; j++) {
            int value = (int)rand() / (RAND_MAX / 300);
            h_dist[i * n_vertices + j] = (value > 300)?INF:value;
            if(i == j) h_dist[i * n_vertices + j] = 0;
        }
    }
#if PRINT_ALL
    for(int i = 0; i < n_vertices; i++) {
        for(int j = 0; j < n_vertices; j++) {
            if(h_dist[i * n_vertices + j] != INF) printf("%d\t", h_dist[i * n_vertices + j]);
            else printf("INF\t");
        }
        printf("\n");
    }
#endif
}

// CPU Implementation ---------------------------------------------------------
void FW_cpu_bottomup(int k, int *dist, int n_vertices) {
    for (int row = 0; row < n_vertices; ++row) {
        int dist_k_col = dist[row * n_vertices + k];  // dist[row][k]
        if (dist_k_col == INF)
            continue;

        for (int col = 0; col < n_vertices; ++col) {
            int dist_k_row = dist[k * n_vertices + col];  // dist[k][col]
            if (dist_k_row == INF)
                continue;

            int dist_index = row * n_vertices + col;  // dist[row][col]
            int new_distance = dist_k_col + dist_k_row;

            if (new_distance < dist[dist_index])
                dist[dist_index] = new_distance;
        }
    }
}

// Main ------------------------------------------------------------------------------------------
int main(int argc, char **argv) {

    const Params p(argc, argv);
    Timer        timer;
    cudaError_t  cudaStatus;

    // Allocate
    int n_vertices;
    n_vertices = p.n_vertices;
    timer.start("Allocation");
    int  * h_dist  = (int *)malloc(sizeof(int) * n_vertices * n_vertices);
    int  * h_dist1  = (int *)malloc(sizeof(int) * n_vertices * n_vertices);
    int  * h_dist2  = (int *)malloc(sizeof(int) * n_vertices * n_vertices);
	int * d_dist_in;
    cudaStatus = cudaMalloc((void**)&d_dist_in, sizeof(int) * n_vertices * n_vertices);
	int * d_dist_out;
    cudaStatus = cudaMalloc((void**)&d_dist_out, sizeof(int) * n_vertices * n_vertices);
    ALLOC_ERR(h_dist, h_dist1, h_dist2);
    CUDA_ERR();
    cudaDeviceSynchronize();
    timer.stop("Allocation");

    // Initialize
    timer.start("Initialization");

    // Generate input
    generate_dist(h_dist, n_vertices);
    
    cudaDeviceSynchronize();
    timer.stop("Initialization");
    timer.print("Initialization", 1);

    // CPU execution (for verification)
    memcpy(h_dist2, h_dist, sizeof(int) * n_vertices * n_vertices);
    for(int k = 0; k < n_vertices; k++) {
        FW_cpu_bottomup(k, h_dist2, n_vertices);
    }

    // Copy to device
    timer.start("Copy To Device");
    cudaStatus = cudaMemcpy(d_dist_in, h_dist, sizeof(int) * n_vertices * n_vertices, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    CUDA_ERR();
    timer.stop("Copy To Device");

    // Launch kernel bottom up
    timer.start("Kernel");
    for(int k = 0; k < n_vertices; k++) {
        cudaStatus = call_FW_bottomup(p.n_gpu_threads, k, d_dist_in, n_vertices);
    }
    cudaDeviceSynchronize();
    CUDA_ERR();
    timer.stop("Kernel");

    // Copy back
    timer.start("Copy Back");
    cudaStatus = cudaMemcpy(h_dist1, d_dist_in, sizeof(int) * n_vertices * n_vertices, cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    CUDA_ERR();
    timer.stop("Copy Back");

    timer.print("Allocation", 1, BLUE);
    timer.print("Copy To Device", 1, CYAN);
    timer.print("Kernel", 1, MAGENTA);
    timer.print("Copy Back", 1, CYAN);

#if PRINT_ALL
    for(int i = 0; i < n_vertices; i++) {
        for(int j = 0; j < n_vertices; j++) {
            if(h_dist1[i * n_vertices + j] != INF) printf("%d\t", h_dist1[i * n_vertices + j]);
            else printf("INF\t");
        }
        printf("\n");
    }
    printf("\n");
    for(int i = 0; i < n_vertices; i++) {
        for(int j = 0; j < n_vertices; j++) {
            if(h_dist2[i * n_vertices + j] != INF) printf("%d\t", h_dist2[i * n_vertices + j]);
            else printf("INF\t");
        }
        printf("\n");
    }
#endif

    // Verify answer
    verify(h_dist1, h_dist2, n_vertices);

    // Free memory
    timer.start("Deallocation");
    free(h_dist);
    free(h_dist1);
    free(h_dist2);
    cudaStatus = cudaFree(d_dist_in);
    cudaStatus = cudaFree(d_dist_out);
    CUDA_ERR();
    cudaDeviceSynchronize();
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
