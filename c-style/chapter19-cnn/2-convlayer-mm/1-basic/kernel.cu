
#include "common.h"
#include "timer.h"

__global__ void ConvLayer_MM_Kernel(int C, int M, int H, int W, int K, float* F, float* X, float* Y) {

  __shared__ float Fds[TILE_WIDTH][TILE_WIDTH];
  __shared__ float Bds[TILE_WIDTH][TILE_WIDTH];

  int bx = blockIdx.x; int by = blockIdx.y; 
  int bz = blockIdx.z; // bz is used for sample index

  int tx = threadIdx.x; int ty = threadIdx.y;

  // Identify the row/column of the Y element to work on
  int Row = by * TILE_WIDTH + ty;
  int Col = bx * TILE_WIDTH + tx;

  // Loop over the F and B tiles for the Y element
  float Pvalue = 0;
  for (int ph = 0; ph < divceil(C*K*K, TILE_WIDTH); ++ph) { 
    // C*K*K is the width of the F matrix

    // Load F and B tiles into shared memory
    Fds[ty][tx] = (Row < M && (ph*TILE_WIDTH+tx) < C*K*K) ? F[Row*(C*K*K) + (ph*TILE_WIDTH+tx)] : 0;

    int u = ph*TILE_WIDTH + ty; 
    int v = Col;

    Bds[ty][tx] = (u < C*K*K && v < (H-K+1)*(W-K+1)) ? X[bz*(C*H*W) + (u/(K*K))*(H*W) + ((u%(K*K))/K + v/(W-K+1))*W + ((u%(K*K))%K + (v%(W-K+1)))] : 0; 

    __syncthreads();

    for (int k = 0; k < TILE_WIDTH; ++k) 
      Pvalue += Fds[ty][k] * Bds[k][tx];

    __syncthreads();
  }
  if(Row < M && Col < (H-K+1)*(W-K+1)) Y[bz*M*(H-K+1)*(W-K+1)+Row*(H-K+1)*(W-K+1)+Col] = Pvalue; 
}

void convlayerforward_mm_gpu(int N, int M, int C, int H_in, int W_in, int K, float* X, float* W, float* Y) {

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
    int W_grid = divceil(W_out*H_out, TILE_WIDTH); // number of tiles in the horizontal dimension of all output feature maps
    int H_grid = divceil(M, TILE_WIDTH); // number of tiles in the vertical dimension of all output feature maps
    dim3 blockDim(TILE_WIDTH, TILE_WIDTH, 1);
    dim3 gridDim(W_grid, H_grid, N);
    ConvLayer_MM_Kernel<<<gridDim, blockDim>>>(C, M, H_in, W_in, K, W_d, X_d, Y_d);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Kernel time (MM)", BLUE);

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
