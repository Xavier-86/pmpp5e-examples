
#define _CUDA_COMPILER_
#include "common.h"
#include <cub/cub.cuh>
#include <stdio.h>

__device__ unsigned int warpIdx() { return threadIdx.x/WARP_SIZE; }
__device__ unsigned int laneIdx() { return threadIdx.x%WARP_SIZE; }

// Device function to initialize O, D, and m arrays
__device__ inline void initialize(float O_i[B_r_warp][d_size], float D_i[B_r_warp], float m_i[B_r_warp]) {







}

// Device function to load Q_i to registers
__device__ inline void load_Q(const float* Q, float Q_i[B_r_warp][d_size], int i) {





}

// Device function to load KT and V to shared memory
__device__ inline void load_KT_and_V(const float* K, const float* V, float* KT_j, float V_j[B_c][d], int j) {






}

// Device function to compute S_ij (attention scores) and find maximum
__device__ inline float compute_S_and_max(const float Q_i[B_r_warp][d_size], const float* KT_j, float S_i[B_r][B_c], int i, int j, int ii, float scaling) {




















}

// Device function to update m_i and D_i based on current maximum
__device__ inline float update_m_and_D(float* m_i, float* D_i, float curr_max_warp, int ii) {








}

// Device function to compute P_ij (softmax probabilities) and update D_i
__device__ inline float compute_P_and_update_D(float S_i[B_r][B_c], float* m_i, float* D_i, int i, int j, int ii) {
















}

// Device function to compute O_ij (output values) and update O_i
__device__ inline void compute_O(const float S_i[B_r][B_c], const float V_j[B_c][d], float O_i[B_r_warp][d_size], int ii, float last_m, float* m_i) {








}

// Device function to store results to global memory
__device__ inline void store_O(float* out_O, float* out_D, const float O_i[B_r_warp][d_size], const float D_i[B_r_warp], int i, int N) {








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
