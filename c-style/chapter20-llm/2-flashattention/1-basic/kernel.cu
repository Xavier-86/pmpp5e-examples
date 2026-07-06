
#define _CUDA_COMPILER_
#include "common.h"
#include <cub/cub.cuh>
#include <stdio.h>

__device__ unsigned int warpIdx() { return threadIdx.x/WARP_SIZE; }
__device__ unsigned int laneIdx() { return threadIdx.x%WARP_SIZE; }

// Device function to initialize O, D, and m arrays
__device__ inline void initialize(float O_i[B_r_warp][d_size], float D_i[B_r_warp], float m_i[B_r_warp]) {
    for (int ii = 0; ii < B_r_warp; ii++) {
        for (int dd = 0; dd < d_size; dd++) {
            O_i[ii][dd] = 0.f;
        }
        D_i[ii] = 0.f;
        m_i[ii] = NEG_INFINITY;
    }
}

// Device function to load Q_i to registers
__device__ inline void load_Q(const float* Q, float Q_i[B_r_warp][d_size], int i) {
    for (int ii = 0; ii < B_r_warp; ii++) {
        for (int dd = laneIdx(), ddd = 0; dd < d; dd += WARP_SIZE, ddd++) {
            Q_i[ii][ddd] = Q[(B_r * i + B_r_warp * warpIdx() + ii) * d + dd];
        }
    }
}

// Device function to load KT and V to shared memory
__device__ inline void load_KT_and_V(const float* K, const float* V, float* KT_j, float V_j[B_c][d], int j) {
    for (int jj = 0; jj < B_c; jj++) {
        for (int dd = threadIdx.x; dd < d; dd += blockDim.x) {
            KT_j[addr(dd * B_c + jj)] = K[(B_c * j + jj) * d + dd]; // Load K^T to shared memory
            V_j[jj][dd] = V[(B_c * j + jj) * d + dd]; // Load V to shared memory
        }
    }
}

// Device function to compute S_ij (attention scores) and find maximum
__device__ inline float compute_S_and_max(const float Q_i[B_r_warp][d_size], const float* KT_j, float S_i[B_r][B_c], int i, int j, int ii, float scaling) {
    typedef cub::WarpReduce<float> WarpReduce; 
    __shared__ typename WarpReduce::TempStorage temp_storage;
    float curr_max = NEG_INFINITY;
    for (int jj = laneIdx(); jj < B_c; jj += WARP_SIZE) {
        float S_ij = 0.f;
        for (int dd = 0; dd < d; dd++) {
            float q = __shfl_sync(0xFFFFFFFF, Q_i[ii][dd / WARP_SIZE], dd % WARP_SIZE);                        
            S_ij += q * KT_j[addr(dd * B_c + jj)]; 
        }
        int row = B_r * i + B_r_warp * warpIdx() + ii;
        int col = B_c * j + jj;
        S_ij = row < col ? NEG_INFINITY : scaling * S_ij;
        S_i[B_r_warp * warpIdx() + ii][jj] = S_ij;

        if(S_ij > curr_max) curr_max = S_ij;
    }
    float curr_max_warp = cub::WarpReduce<float>(temp_storage).Reduce(curr_max, cub::Max());
    curr_max_warp = __shfl_sync(0xFFFFFFFF, curr_max_warp, 0);
    
    return curr_max_warp;
}

// Device function to update m_i and D_i based on current maximum
__device__ inline float update_m_and_D(float* m_i, float* D_i, float curr_max_warp, int ii) {
    float last_m = m_i[ii];
    float D = D_i[ii];
    if (m_i[ii] < curr_max_warp) {
        m_i[ii] = curr_max_warp;
        D *= exp(last_m - m_i[ii]);
    }
    D_i[ii] = D;
    return last_m;
}

// Device function to compute P_ij (softmax probabilities) and update D_i
__device__ inline float compute_P_and_update_D(float S_i[B_r][B_c], float* m_i, float* D_i, int i, int j, int ii) {
    typedef cub::WarpReduce<float> WarpReduce; 
    __shared__ typename WarpReduce::TempStorage temp_storage;
        float curr_sum = 0.f;
    for (int jj = laneIdx(); jj < B_c; jj += WARP_SIZE) {
        int row = B_r * i + B_r_warp * warpIdx() + ii;
        int col = B_c * j + jj;
        float P_ij = row < col ? 0 : (exp(S_i[B_r_warp * warpIdx() + ii][jj] - m_i[ii]));
        S_i[B_r_warp * warpIdx() + ii][jj] = P_ij;

        curr_sum += P_ij;
    }
    float curr_sum_warp = cub::WarpReduce<float>(temp_storage).Reduce(curr_sum, cub::Sum());
    curr_sum_warp = __shfl_sync(0xFFFFFFFF, curr_sum_warp, 0);
    D_i[ii] += curr_sum_warp;
    
    return curr_sum_warp;
}

// Device function to compute O_ij (output values) and update O_i
__device__ inline void compute_O(const float S_i[B_r][B_c], const float V_j[B_c][d], float O_i[B_r_warp][d_size], int ii, float last_m, float* m_i) {
    for (int dd = laneIdx(), ddd = 0; dd < d; dd += WARP_SIZE, ddd++) {
        O_i[ii][ddd] *= exp(last_m - m_i[ii]);
        float O_ij = 0.f;
        for (int jj = 0; jj < B_c; jj++) {
            O_ij += S_i[B_r_warp * warpIdx() + ii][jj] * V_j[jj][dd];
        }
        O_i[ii][ddd] += O_ij;
    }
}

// Device function to store results to global memory
__device__ inline void store_O(float* out_O, float* out_D, const float O_i[B_r_warp][d_size], const float D_i[B_r_warp], int i, int N) {
    for (int ii = 0; ii < B_r_warp; ii++) {
        int row = B_r * i + B_r_warp * warpIdx() + ii;
        for (int dd = 0; dd < d_size; dd++) {
            int col = dd * WARP_SIZE + laneIdx();
            if(row < N && col < d) out_O[row * d + col] = O_i[ii][dd] / D_i[ii];
        }
        if(laneIdx() == 0) out_D[row] = D_i[ii];
    }
}

__global__ void flashattention_forward_kernel(const float* Q, const float* K, const float* V, const int N, 
                    const int T_c, const int T_r, const float scaling,
                    float* out_D, float* out_O) {

    __shared__ float KT_j[B_c * d + ((B_c * d) >> LOG_NUM_BANKS)];  
    __shared__ float S_i[B_r][B_c];
    __shared__ float V_j[B_c][d];

    for (int i = blockIdx.x; i < T_r; i+=gridDim.x) {
        // Initialize O, D, and m
        float O_i[B_r_warp][d_size];
        float D_i[B_r_warp];
        float m_i[B_r_warp];
        initialize(O_i, D_i, m_i);
        
        float Q_i[B_r_warp][d_size];
        // Load Qi to registers
        load_Q(Q, Q_i, i);
        
        for (int j = 0; j < T_c; j++) {
            // Load KT and V to shared memory
            load_KT_and_V(K, V, KT_j, V_j, j);
            __syncthreads();

            // S_i = scale_factor * (Q_i @ K_j.T);
            for (int ii = 0; ii < B_r_warp; ii++) {
                float curr_max_warp = compute_S_and_max(Q_i, KT_j, S_i, i, j, ii, scaling);

                // Update m_i and D_i based on current maximum
                float last_m = update_m_and_D(m_i, D_i, curr_max_warp, ii);

                float curr_sum_warp = compute_P_and_update_D(S_i, m_i, D_i, i, j, ii);

                compute_O(S_i, V_j, O_i, ii, last_m, m_i);
            }
            __syncthreads();
        }
        
        // Store results to global memory
        store_O(out_O, out_D, O_i, D_i, i, N);
    }
}

cudaError_t flashattention_forward(float* O, float* L, float* Q, float* K, float* V, int N, int d) {

    // Number of tiles
    const int Tc = ceil((float) N / B_c); const int Tr = ceil((float) N / B_r);
    const float softmax_scale = 1.0 / sqrt(d);

    // Calculate SRAM size needed per block
    const int sram_size = (2 * B_c * d * sizeof(float)) + ((B_c * d * sizeof(float)) >> LOG_NUM_BANKS) + (B_c * B_r * sizeof(float));
    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    printf("Max shared memory: %d, requested shared memory: %d \n", max_sram_size, sram_size);

    dim3 grid_dim(Tr, 1);  
    dim3 block_dim(block_size, 1);  

    flashattention_forward_kernel<<<grid_dim, block_dim>>>(
        Q, K, V,
        N, Tc, Tr, softmax_scale,
        L, O
    );

    cudaError_t err = cudaGetLastError(); 
    return err;
}
