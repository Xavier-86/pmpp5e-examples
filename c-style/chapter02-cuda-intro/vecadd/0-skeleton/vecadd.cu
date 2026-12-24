
#include "timer.h"

constexpr unsigned int BLOCK_SIZE = 256;

__device__ __host__ float f_add(float a, float b) {
    return a + b;
}

__host__ void vecadd_cpu(float* x, float* y, float* z, int N) {
    for(unsigned int i = 0; i < N; i++)
        z[i] = f_add(x[i], y[i]);
}

__global__ void vecadd_gpu_kernel(float* x, float* y, float* z, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= N) return;
    z[i] = f_add(x[i], y[i]);
}

__host__ void vecadd_gpu(float* x, float* y, float* z, int N) {
    float *x_d, *y_d, *z_d;
    size_t size = N * sizeof(float);

    cudaMalloc((void**) &x_d, size);
    cudaMalloc((void**) &y_d, size);
    cudaMalloc((void**) &z_d, size);

    cudaMemcpy(x_d, x, size, cudaMemcpyHostToDevice);
    cudaMemcpy(y_d, y, size, cudaMemcpyHostToDevice);

    vecadd_gpu_kernel<<<ceil(N / (double)BLOCK_SIZE), BLOCK_SIZE>>> (x_d, y_d, z_d, N);

    cudaMemcpy(z, z_d, size, cudaMemcpyDeviceToHost);

    cudaFree(x_d);
    cudaFree(y_d);
    cudaFree(z_d);
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int N = (argc > 1)?(atoi(argv[1])):(1 << 25);
    float* x = (float*) malloc(N*sizeof(float));
    float* y = (float*) malloc(N*sizeof(float));
    float* z = (float*) malloc(N*sizeof(float));
    for (unsigned int i = 0; i < N; ++i) {
        x[i] = rand();
        y[i] = rand();
    }

    // Vector addition on CPU
    startTime(&timer);
    vecadd_cpu(x, y, z, N);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Vector addition on GPU
    startTime(&timer);
    vecadd_gpu(x, y, z, N);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Free memory
    free(x);
    free(y);
    free(z);

    return 0;

}

