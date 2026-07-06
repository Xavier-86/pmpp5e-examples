
#include "common.h"
#include "timer.h"

__global__ void 
ConvLayerForward_Kernel(int M, int H_out, int W_out, int H_in, int W_in, int C, int W_grid, int K, float* X, float* W, float* Y) {












}

void convlayerforward_gpu(int N, int M, int C, int H_in, int W_in, int K, float* X, float* W, float* Y) {

    Timer timer;

    int H_out = H_in - K + 1;
    int W_out = W_in - K + 1;
    // Allocate GPU memory
    startTime(&timer);
    float *X_d, *W_d, *Y_d;
    cudaMalloc((void**) &X_d, N*C*W_in*H_in*sizeof(float));
    cudaMalloc((void**) &W_d, M*C*K*K*sizeof(float));
    cudaMalloc((void**) &Y_d, N*M*W_out*H_out*sizeof(float));
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Allocation time");

    // Copy data and filter to GPU
    startTime(&timer);
    cudaMemcpy(X_d, X, N*C*W_in*H_in*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(W_d, W, M*C*K*K*sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Copy to GPU time");

    // Call kernel
    startTime(&timer);
    int W_grid =     ; // COMPLETE THIS
    int H_grid =     ; // COMPLETE THIS
    int T =     ; // COMPLETE THIS
    dim3 blockDim(TILE_WIDTH, TILE_WIDTH, 1);
    dim3 gridDim(         /* COMPLETE THIS */ );
    ConvLayerForward_Kernel<<<gridDim, blockDim>>>(M, H_out, W_out, H_in, W_in, C, W_grid, K, X_d, W_d, Y_d);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Kernel time", GREEN);

    // Copy data from GPU
    startTime(&timer);
    cudaMemcpy(Y, Y_d, N*M*W_out*H_out*sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Copy from GPU time");

    // Free GPU memory
    startTime(&timer);
    cudaFree(X_d);
    cudaFree(W_d);
    cudaFree(Y_d);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Deallocation time");

}
