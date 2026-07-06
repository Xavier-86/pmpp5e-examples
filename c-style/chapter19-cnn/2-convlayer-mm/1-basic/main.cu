
#include "common.h"
#include "timer.h"

void convLayer_batched(int N, int M, int C, int H_in, int W_in, int K, float* X, float* W, float* Y) { 
   int H_out = H_in - K + 1;
   int W_out = W_in - K + 1;  
   for(int n = 0;  n < N;  n++) // for each sample in the batch
      for(int m = 0;  m < M;  m++) // for each output feature map
         for(int h = 0; h < H_out; h++) // for each output element
            for(int w = 0; w < W_out; w++) {
                _Y(n, m, h, w) = 0;
               for(int c = 0;  c < C; c++) // sum over all input feature maps
                  for(int p = 0; p < K; p++) // K x K  filter
                     for(int q = 0; q < K; q++)
                        _Y(n, m, h, w) = _Y(n, m, h, w) + _X(n, c, h+p, w+q) * _W(m, c, p, q);
            }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int H_in = (argc > 1)?(atoi(argv[1])):2048; // Input feature map height
    unsigned int W_in = (argc > 2)?(atoi(argv[2])):2048; // Input feature map width
    unsigned int K = (argc > 3)?(atoi(argv[3])):3; // Height and width of convolution filter
    int H_out = H_in - K + 1;
    int W_out = W_in - K + 1;  
    unsigned int C = (argc > 4)?(atoi(argv[4])):3; // Number of input feature maps (channels)
    unsigned int M = (argc > 5)?(atoi(argv[5])):2; // Number of output feature maps
    unsigned int N = (argc > 6)?(atoi(argv[6])):4; // Batch size
    float* X = (float*) malloc(N*C*W_in*H_in*sizeof(float));
    float* W = (float*) malloc(M*C*K*K*sizeof(float));
    float* Y_cpu = (float*) malloc(N*M*W_out*H_out*sizeof(float));
    float* Y_gpu = (float*) malloc(N*M*W_out*H_out*sizeof(float));
    for (unsigned int m = 0; m < M; ++m) {
        for (unsigned int c = 0; c < C; ++c) {
            for (unsigned int filterRow = 0; filterRow < K; ++filterRow) {
                for (unsigned int filterCol = 0; filterCol < K; ++filterCol) {
                    W[m*(C*K*K)+c*(K*K)+filterRow*K+filterCol] = rand()*100.0/RAND_MAX;
                }
            }
        }
    }
    for (unsigned int n = 0; n < N; ++n) {
        for (unsigned int c = 0; c < C; ++c) {
            for (unsigned int row = 0; row < H_in; ++row) {
                for (unsigned int col = 0; col < W_in; ++col) {
                    X[n*(C*H_in*W_in)+c*(H_in*W_in)+row*W_in + col] = rand()*100.0/RAND_MAX;
                }
            }
        }
    }

    // Compute on CPU
    startTime(&timer);
    convLayer_batched(N, M, C, H_in, W_in, K, X, W, Y_cpu);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute MM on GPU
    startTime(&timer);
    convlayerforward_mm_gpu(N, M, C, H_in, W_in, K, X, W, Y_gpu);
    stopTime(&timer);
    printElapsedTime(timer, "GPU MM time", DBLUE);

#if 0
    // Print results
    for (unsigned int n = 0; n < N; ++n) {
        for (unsigned int m = 0; m < M; ++m) {
            for (unsigned int row = 0; row < H_out; ++row) {
                for (unsigned int col = 0; col < W_out; ++col) {
                    printf("%.1f\t", Y_cpu[n*(M*H_out*W_out)+m*(H_out*W_out)+row*W_out + col]);
                }
                printf("\n");
            }
            printf("\n\n");
        }
    }
    for (unsigned int n = 0; n < N; ++n) {
        for (unsigned int m = 0; m < M; ++m) {
            for (unsigned int row = 0; row < H_out; ++row) {
                for (unsigned int col = 0; col < W_out; ++col) {
                    printf("%.1f\t", Y_gpu[n*(M*H_out*W_out)+m*(H_out*W_out)+row*W_out + col]);
                }
                printf("\n");
            }
            printf("\n\n");
        }
    }
#endif

    // Verify result
    for (unsigned int n = 0; n < N; ++n) {
        for (unsigned int m = 0; m < M; ++m) {
            for (unsigned int row = 0; row < H_out; ++row) {
                for (unsigned int col = 0; col < W_out; ++col) {
                    float diff = (Y_cpu[n*(M*H_out*W_out)+m*(H_out*W_out)+row*W_out + col] - Y_gpu[n*(M*H_out*W_out)+m*(H_out*W_out)+row*W_out + col])/Y_cpu[n*(M*H_out*W_out)+m*(H_out*W_out)+row*W_out + col];
                    const float tolerance = 0.00001;
                    if(diff > tolerance || diff < -tolerance) {
                        printf("1. Mismatch at row %u, col %u (CPU result = %e, GPU result = %e)\n", row, col, Y_cpu[n*(M*H_out*W_out)+m*(H_out*W_out)+row*W_out + col], Y_gpu[n*(M*H_out*W_out)+m*(H_out*W_out)+row*W_out + col]);
                        exit(0);
                    }
                }
            }
        }
    }

    // Free memory
    free(X);
    free(W);
    free(Y_cpu);
    free(Y_gpu);

    return 0;

}

