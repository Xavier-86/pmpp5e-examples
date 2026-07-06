
#include "common.h"
#include "timer.h"

__global__ void 
ConvLayerForward_Kernel(int M, int H_out, int W_out, int H_in, int W_in, int C, int W_grid, int K, float* X, float* W, float* Y) {
   int m = blockIdx.x;
   int h = (blockIdx.y / W_grid) * TILE_WIDTH + threadIdx.y;
   int w = (blockIdx.y % W_grid) * TILE_WIDTH + threadIdx.x;
   int n = blockIdx.z;
   if(h >= H_out || w >= W_out) return;
   float acc = 0.;
   for (int c = 0;  c < C; c++) { // sum over all input channels
      for (int p = 0; p < K; p++) // loop over KxK filter
         for (int q = 0; q < K; q++)  
            acc += _X(n, c, h + p, w + q) * _W(m, c, p, q);
   }
   _Y(n, m, h, w) = acc;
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
    int W_grid = divceil(W_out, TILE_WIDTH); //W_out/TILE_WIDTH; // number of tiles in the horizontal dimension of each output feature map
    int H_grid = divceil(H_out, TILE_WIDTH); //H_out/TILE_WIDTH; // number of tiles in the vertical dimension of each output feature map
    int T = H_grid * W_grid; // Total number of tiles in each output feature map
    dim3 blockDim(TILE_WIDTH, TILE_WIDTH, 1);
    dim3 gridDim(M, T, N);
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
