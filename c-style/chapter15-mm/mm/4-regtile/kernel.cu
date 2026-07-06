
#include "common.h"
#include "timer.h"

#define NUM_THREADS_PER_BLOCK 256

#define bM 128
#define bN 128
#define bK 8

#define tM 8
#define tN 8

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

__device__ __forceinline__ void clear(float C_r[][tN], unsigned int m, unsigned int n) {
    #pragma unroll
    for(unsigned int row = 0; row < m; ++row) {
        #pragma unroll
        for(unsigned int col = 0; col < n; ++col) {
            C_r[row][col] = 0.0f;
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

__device__ __forceinline__ void mm(const unsigned int m, const unsigned int n, const unsigned int k, float* a, unsigned int lda, float* b, unsigned int ldb, float c[][tN]) {

    #pragma unroll
    for(unsigned int i = 0; i < k; ++i) {

        // Load A strip to registers
        float a_r[tM];
        #pragma unroll
        for(unsigned int row = 0; row < m; ++row) {
            a_r[row] = a[row*lda + i];
        }

        // Load B strip to registers
        float b_r[tN];
        #pragma unroll
        for(unsigned int col = 0; col < n; ++col) {
            b_r[col] = b[i*ldb + col];
        }

        // Compute with strips
        #pragma unroll
        for(unsigned int row = 0; row < m; ++row) {
            #pragma unroll
            for(unsigned int col = 0; col < n; ++col) {
                c[row][col] += a_r[row]*b_r[col];
            }
        }

    }

}

__device__ __forceinline__ void writeTile(float*c, unsigned int ldc, unsigned int maxRow, unsigned int maxCol, float C_r[][tN], unsigned int m, unsigned int n) {
    if(m <= maxRow && n <= maxCol) {
        #pragma unroll
        for(unsigned int row = 0; row < m; ++row) {
            #pragma unroll
            for(unsigned int col = 0; col < n; col += 4) {
                float4 val;
                val.x = C_r[row][col];
                val.y = C_r[row][col + 1];
                val.z = C_r[row][col + 2];
                val.w = C_r[row][col + 3];
                ((float4*)c)[row*(ldc/4) + col/4] = val;
            }
        }
    } else {
        #pragma unroll
        for(unsigned int row = 0; row < m; ++row) {
            #pragma unroll
            for(unsigned int col = 0; col < n; ++col) {
                if(row < maxRow && col < maxCol) {
                    c[row*ldc + col] = C_r[row][col];
                }
            }
        }
    }
}

__global__ void mm_tiled_kernel(float* A, float* B, float* C, unsigned int M, unsigned int N, unsigned int K) {

    // Identify the block's tile
    unsigned int bRow = blockIdx.y*bM;
    unsigned int bCol = blockIdx.x*bN;

    // Identify the thread's tile within the block
    unsigned int tilesPerBlockX = bN/tN;
    unsigned int ty = threadIdx.x/tilesPerBlockX;
    unsigned int tx = threadIdx.x%tilesPerBlockX;
    unsigned int tRow = ty*tM;
    unsigned int tCol = tx*tN;

    // Initialize the output tile
    float C_r[tM][tN];
    clear(C_r, tM, tN);

    // Iterate over input tiles
    for(unsigned int tile = 0; tile < (K + bK - 1)/bK; ++tile) {

        // Load A and B tiles to shared memory
        __shared__ float A_s[bM*bK];
        __shared__ float B_s[bK*bN];
        loadTile(&A[bRow*K + tile*bK], K, M - bRow, K - tile*bK, &A_s[0], bK, bM, bK);
        loadTile(&B[tile*bK*N + bCol], N, K - tile*bK, N - bCol, &B_s[0], bN, bK, bN);
        __syncthreads();

        // Compute with shared memory tiles
        mm(tM, tN, bK, &A_s[tRow*bK], bK, &B_s[tCol], bN, C_r);
        __syncthreads();

    }

    // Write output tile
    float* c = &C[(bRow + tRow)*N + bCol + tCol];
    unsigned int maxRow = (bRow + tRow < M)?(M - (bRow + tRow)):0;
    unsigned int maxCol = (bCol + tCol < N)?(N - (bCol + tCol)):0;
    writeTile(c, N, maxRow, maxCol, C_r, tM, tN);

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

