#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include "common.h"
#include "input.h"
#include "params.h"
#include "timer.h"
#include "verify.h"

int main(int argc, char **argv) {

    struct Params p = input_params(argc, argv);
    Timer        timer;
    cudaError_t  cudaStatus;

    cudaSetDevice(p.device);
    cudaDeviceProp device_properties;
    cudaGetDeviceProperties(&device_properties, p.device);
    printf("%s\n", device_properties.name);

    // Reference/read allocation
    T* rea = (T*)malloc(p.length * sizeof(T));
    T* ref = (T*)malloc(p.length * sizeof(T));
    T* rea_d;
    cudaStatus = cudaMalloc((void**)&rea_d, p.length * sizeof(T));
    T* ref_d;
    cudaStatus = cudaMalloc((void**)&ref_d, p.length * sizeof(T));

    // Scoring matrices allocation
    unsigned int L = p.length + 1;
    int* sw_output_dh = (int*)malloc(L * L * sizeof(int));
    int* sw_output_d;
    cudaStatus = cudaMalloc((void**)&sw_output_d, L * L * sizeof(int));
    cudaDeviceSynchronize();
    CUDA_ERR();

    // Create input sequences
    for(int x = 0; x < p.length; x++) {
        ref[x] = rand()%256;
    }
    generateQuery(ref, rea, p.length);
	
    // CPU-GPU 
    cudaStatus = cudaMemcpy(rea_d, rea, p.length * sizeof(T), cudaMemcpyHostToDevice);
    cudaStatus = cudaMemcpy(ref_d, ref, p.length * sizeof(T), cudaMemcpyHostToDevice);
    CUDA_ERR();

    // Loop over main kernel
    cudaMemset(sw_output_d, 0, L * L * sizeof(int));
    cudaDeviceSynchronize();
    CUDA_ERR();

    // GPU
    timer.start("Kernel");
    cudaStatus = call_sw_square(p.n_gpu_threads, sw_output_d, rea_d, ref_d, L);
    timer.stop("Kernel");

    CUDA_ERR();

    // GPU-CPU copy and verify
    cudaStatus = cudaMemcpy(sw_output_dh, sw_output_d, L * L * sizeof(int), cudaMemcpyDeviceToHost);
    timer.print("Kernel", 1, MAGENTA);
    verify(sw_output_dh, rea, ref, L);
    free(sw_output_dh);
    cudaFree(sw_output_d);

    CUDA_ERR();

    // Free
    free(rea);
    free(ref);
    cudaFree(rea_d);
    cudaFree(ref_d);
}