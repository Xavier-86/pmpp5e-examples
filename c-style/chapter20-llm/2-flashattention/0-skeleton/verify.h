
#ifndef _VERIFY_H_
#define _VERIFY_H_

#include "common.h"
#include "timer.h"
#include <math.h>
#include <float.h>
#include <cstdlib>
#include <cstdio>

// CPU baseline implementation for verification
// Performs: S = Q * K^T * softmax_scale, then softmax with causal mask, then O = S * V
// This produces the same results as Flash Attention but using standard (non-tiled) computation
inline void flashattention_forward_cpu(float* S, float* O, float* L, float* Q, float* K, float* V, int N, int d_dim) {
    
    const float softmax_scale = 1.0f / sqrtf((float)d_dim);

    // Step 1: Matrix multiplication S = Q * K^T * softmax_scale
    // Q is N x d, K is N x d, so K^T is d x N
    // Result S is N x N
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < N; col++) {
            float sum = 0.0f;
            for (int i = 0; i < d_dim; i++) {
                // Q[row, i] * K[col, i] (transposing K)
                sum += Q[row * d_dim + i] * K[col * d_dim + i];
            }
            S[row * N + col] = sum * softmax_scale;
        }
    }

    // Step 2: Softmax with causal masking
    // For each row, only elements 0..row are valid (causal mask: col <= row)
    // Elements where row < col get -infinity before softmax (become 0 after)
    for (int row = 0; row < N; row++) {
        float* S_row = &S[row * N];
        
        // Find max value in valid region (0 to row inclusive)
        float max_val = -FLT_MAX;
        for (int col = 0; col <= row; col++) {
            if (S_row[col] > max_val) {
                max_val = S_row[col];
            }
        }

        // Compute sum of exponentials in valid region
        float sum_exp = 0.0f;
        for (int col = 0; col <= row; col++) {
            sum_exp += expf(S_row[col] - max_val);
        }

        // Store sum in L (this is D_i in Flash Attention)
        L[row] = sum_exp;

        // Apply softmax: exp(x - max) / sum for valid region, 0 for invalid region
        for (int col = 0; col < N; col++) {
            if (col <= row) {
                S[row * N + col] = expf(S_row[col] - max_val) / sum_exp;
            } else {
                S[row * N + col] = 0.0f;
            }
        }
    }

    // Step 3: Matrix multiplication O = S * V
    // S is N x N (after softmax), V is N x d
    // Result O is N x d
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < d_dim; col++) {
            float sum = 0.0f;
            for (int i = 0; i < N; i++) {
                sum += S[row * N + i] * V[i * d_dim + col];
            }
            O[row * d_dim + col] = sum;
        }
    }
}

// Verification function comparing GPU output against CPU baseline
inline int verify(float *O_gpu, float* Q, float* K, float* V, float *L_gpu, int N_val, int d_dim) {
    // Allocate temporary arrays for CPU computation
    float* S_cpu = (float*)malloc(sizeof(float) * N_val * N_val);
    float* O_cpu = (float*)malloc(sizeof(float) * N_val * d_dim);
    float* L_cpu = (float*)malloc(sizeof(float) * N_val);

    if (S_cpu == NULL || O_cpu == NULL || L_cpu == NULL) {
        fprintf(stderr, "Failed to allocate memory for CPU verification\n");
        exit(EXIT_FAILURE);
    }

    // Compute CPU baseline
    flashattention_forward_cpu(S_cpu, O_cpu, L_cpu, Q, K, V, N_val, d_dim);

    // Compare L values
    double sum_delta = 0;
    double sum_ref = 0;
    for (int i = 0; i < N_val; i++) {
        sum_delta += fabs(L_cpu[i] - L_gpu[i]);
        sum_ref += fabs(L_gpu[i]);
        if (std::fabs(L_cpu[i] - L_gpu[i]) >= 1e-2) {
            printf("%sL element %d does not match the expected value: GPU=%.6f, CPU=%.6f%s\n", RED, i, L_gpu[i], L_cpu[i], RESET);
            free(S_cpu);
            free(O_cpu);
            free(L_cpu);
            exit(EXIT_FAILURE);
        }
    }
    double L1norm = (sum_ref > 0) ? (sum_delta / sum_ref) : sum_delta;
    if (L1norm >= 1e-6) {
        printf("%sWarning: L1 norm for L is %.6e%s\n", YELLOW, L1norm, RESET);
    }

    // Compare O values
    sum_delta = 0;
    sum_ref = 0;
    int size = N_val * d_dim;
    for (int i = 0; i < size; i++) {
        sum_delta += fabs(O_cpu[i] - O_gpu[i]);
        sum_ref += fabs(O_gpu[i]);
        if (std::fabs(O_cpu[i] - O_gpu[i]) >= 1e-2) {
            printf("%sOutput element %d does not match the expected value: GPU=%.8f, CPU=%.8f%s\n", RED, i, O_gpu[i], O_cpu[i], RESET);
            free(S_cpu);
            free(O_cpu);
            free(L_cpu);
            exit(EXIT_FAILURE);
        }
    }
    L1norm = (sum_ref > 0) ? (sum_delta / sum_ref) : sum_delta;
    if (L1norm >= 1e-6) {
        printf("%sWarning: L1 norm for O is %.6e%s\n", YELLOW, L1norm, RESET);
    }

    printf("%sVerification passed! GPU results match CPU baseline.%s\n", DGREEN, RESET);

    // Free temporary arrays
    free(S_cpu);
    free(O_cpu);
    free(L_cpu);

    return 0;
}

#endif
