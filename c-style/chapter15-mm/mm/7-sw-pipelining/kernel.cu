
#include "common.h"
#include "timer.h"

#define NUM_THREADS_PER_BLOCK 256

#define bM 128
#define bN 128
#define bK 8

#define wM 64
#define wN 32

#define qM 32
#define qN 16

#define tM 4
#define tN 4

#if (NUM_THREADS_PER_BLOCK%bK == 0) && (bM%(NUM_THREADS_PER_BLOCK/bK) == 0)
#else
#error incompatible tile sizes
#endif

#if (NUM_THREADS_PER_BLOCK%bN == 0) && (bK%(NUM_THREADS_PER_BLOCK/bN) == 0)
#else
#error incompatible tile sizes
#endif

#if bK%4 != 0
#error incompatible tile size for vector loads
#endif

#if tN%4 != 0
#error incompatible tile size for vector stores
#endif

__device__ __forceinline__ void clear(float C_r[][wN/qN][tM][tN], unsigned int nqy, unsigned int nqx, unsigned int m, unsigned int n) {
    #pragma unroll
    for(unsigned int qy = 0; qy < nqy; ++qy) {
        #pragma unroll
        for(unsigned int qx = 0; qx < nqx; ++qx) {
            #pragma unroll
            for(unsigned int row = 0; row < m; ++row) {
                #pragma unroll
                for(unsigned int col = 0; col < n; ++col) {
                    C_r[qy][qx][row][col] = 0.0f;
                }
            }
        }
    }
}

__device__ __forceinline__ void loadTile(float* T, unsigned int ldt, unsigned int maxRow, unsigned int maxCol, float* T_s, unsigned int ldts, unsigned int height, unsigned int width) {
    unsigned int rowsPerSubTile = NUM_THREADS_PER_BLOCK/width;
    unsigned int numSubtiles = height/rowsPerSubTile;
    #pragma unroll
    for(unsigned int subTile = 0; subTile < numSubtiles; ++subTile) {
        unsigned int row = subTile*rowsPerSubTile + threadIdx.x/width;
        unsigned int col = threadIdx.x%width;
        if(row < maxRow && col < maxCol) {
            T_s[row*ldts + col] = T[row*ldt + col];
        } else {
            T_s[row*ldts + col] = 0.0f;
        }
    }
}

__device__ __forceinline__ void mm(const unsigned int nqy, const unsigned int nqx, const unsigned int m, const unsigned int n, const unsigned int k, float* a, unsigned int lda, float* b, unsigned int ldb, float c[][wN/qN][tM][tN]) {

    #pragma unroll
    for(unsigned int i = 0; i < k; ++i) {

        // Load A strip to registers
        float a_r[wM/qM][tM];
        #pragma unroll
        for(unsigned int qy = 0; qy < nqy; ++qy) {
            #pragma unroll
            for(unsigned int row = 0; row < m; ++row) {
                a_r[qy][row] = a[(qy*qM + row)*lda + i];
            }
        }

        // Load B strip to registers
        float b_r[wN/qN][tN];
        #pragma unroll
        for(unsigned int qx = 0; qx < nqx; ++qx) {
            #pragma unroll
            for(unsigned int col = 0; col < n; ++col) {
                b_r[qx][col] = b[i*ldb + qx*qN + col];
            }
        }

        // Compute with strips
        #pragma unroll
        for(unsigned int qy = 0; qy < nqy; ++qy) {
            #pragma unroll
            for(unsigned int qx = 0; qx < nqx; ++qx) {
                #pragma unroll
                for(unsigned int row = 0; row < m; ++row) {
                    #pragma unroll
                    for(unsigned int col = 0; col < n; ++col) {
                        c[qy][qx][row][col] += a_r[qy][row]*b_r[qx][col];
                    }
                }
            }
        }

    }

}

__device__ __forceinline__ void writeTile(float*c, unsigned int ldc, unsigned int maxRow, unsigned int maxCol, float C_r[][wN/qN][tM][tN], unsigned int nqy, unsigned int nqx, unsigned int m, unsigned int n) {

    #pragma unroll
    for(unsigned int qy = 0; qy < nqy; ++qy) {
        #pragma unroll
        for(unsigned int qx = 0; qx < nqx; ++qx) {
            if(qy*qM + m <= maxRow && qx*qN + n <= maxCol) {
                #pragma unroll
                for(unsigned int row = 0; row < m; ++row) {
                    #pragma unroll
                    for(unsigned int col = 0; col < n; col += 4) {
                        float4 val;
                        val.x = C_r[qy][qx][row][col];
                        val.y = C_r[qy][qx][row][col + 1];
                        val.z = C_r[qy][qx][row][col + 2];
                        val.w = C_r[qy][qx][row][col + 3];
                        ((float4*)c)[(qy*qM + row)*(ldc/4) + (qx*qN + col)/4] = val;
                    }
                }
            } else {
                #pragma unroll
                for(unsigned int row = 0; row < m; ++row) {
                    #pragma unroll
                    for(unsigned int col = 0; col < n; ++col) {
                        if(qy*qM + row < maxRow && qx*qN + col < maxCol) {
                            c[(qy*qM + row)*ldc + qx*qN + col] = C_r[qy][qx][row][col];
                        }
                    }
                }
            }
        }
    }
}

__global__ void mm_tiled_kernel(float* A, float* B, float* C, unsigned int M, unsigned int N, unsigned int K) {

    // Identify the block's tile
    unsigned int bRow = blockIdx.y*bM;
    unsigned int bCol = blockIdx.x*bN;

    // Identify a warp's tile within the block
    unsigned int warpsPerBlockX = bN/wN;
    unsigned int w = threadIdx.x/32;
    unsigned int wy = w/warpsPerBlockX;
    unsigned int wx = w%warpsPerBlockX;
    unsigned int wRow = wy*wM;
    unsigned int wCol = wx*wN;

    // Identify the thread's tile within the warp's top-left quadrant
    unsigned int threadsPerWarpX = qN/tN;
    unsigned int ty = (threadIdx.x%32)/threadsPerWarpX;
    unsigned int tx = threadIdx.x%threadsPerWarpX;
    unsigned int tRow = ty*tM;
    unsigned int tCol = tx*tN;

    // Initialize the output tile
    float C_r[wM/qM][wN/qN][tM][tN];
    clear(C_r, wM/qM, wN/qN, tM, tN);

    // Pre-fetch first iteration tiles to shared memory
    __shared__ float A1_s[bM*(bK + 1)];
    __shared__ float A2_s[bM*(bK + 1)];
    __shared__ float B1_s[bK*bN];
    __shared__ float B2_s[bK*bN];
    float* Acurr_s = A1_s;
    float* Anext_s = A2_s;
    float* Bcurr_s = B1_s;
    float* Bnext_s = B2_s;
    loadTile(&A[bRow*K], K, M - bRow, K, &Acurr_s[0], bK + 1, bM, bK);
    loadTile(&B[bCol], N, K, N - bCol, &Bcurr_s[0], bN, bK, bN);
    __syncthreads();

    // Iterate over input tiles
    for(unsigned int tile = 0; tile < (K + bK - 1)/bK - 1; ++tile) {

        // Compute with current iteration shared memory tiles
        mm(wM/qM, wN/qN, tM, tN, bK, &Acurr_s[(wRow + tRow)*(bK + 1)], bK + 1, &Bcurr_s[wCol + tCol], bN, C_r);

        // Load next iteration A and B tiles to shared memory
        loadTile(&A[bRow*K + (tile + 1)*bK], K, M - bRow, K - (tile + 1)*bK, &Anext_s[0], bK + 1, bM, bK);
        loadTile(&B[(tile + 1)*bK*N + bCol], N, K - (tile + 1)*bK, N - bCol, &Bnext_s[0], bN, bK, bN);

        __syncthreads();

        // Swap buffers
        float* Atmp_s = Acurr_s;
        Acurr_s = Anext_s;
        Anext_s = Atmp_s;
        float* Btmp_s = Bcurr_s;
        Bcurr_s = Bnext_s;
        Bnext_s = Btmp_s;

    }

    // Compute with the last iteration shared memory tiles
    mm(wM/qM, wN/qN, tM, tN, bK, &Acurr_s[(wRow + tRow)*(bK + 1)], bK + 1, &Bcurr_s[wCol + tCol], bN, C_r);

    // Write output tile
    float* c = &C[(bRow + wRow + tRow)*N + bCol + wCol + tCol];
    unsigned int maxRow = (bRow + wRow + tRow < M)?(M - (bRow + wRow + tRow)):0;
    unsigned int maxCol = (bCol + wCol + tCol < N)?(N - (bCol + wCol + tCol)):0;
    writeTile(c, N, maxRow, maxCol, C_r, wM/qM, wN/qN, tM, tN);

}

void mm_gpu(float* A, float* B, float* C, unsigned int M, unsigned int N, unsigned int K) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    float *A_d, *B_d, *C_d;
    cudaMalloc((void**) &A_d, M*K*sizeof(float));
    cudaMalloc((void**) &B_d, K*N*sizeof(float));
    cudaMalloc((void**) &C_d, M*N*sizeof(float));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(A_d, A, M*K*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B, K*N*sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    unsigned int numReps = 5;
    for(unsigned int rep = 0; rep < numReps; ++rep) {
        printf("Rep %d ... ", rep);
        cudaEventRecord(start);
        dim3 numThreadsPerBlock(NUM_THREADS_PER_BLOCK);
        dim3 numBlocks((N + bN - 1)/bN, (M + bM - 1)/bM);
        mm_tiled_kernel <<< numBlocks, numThreadsPerBlock >>> (A_d, B_d, C_d, M, N, K);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&elapsedTime, start, stop);
        printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);
    }

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(C, C_d, M*N*sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

