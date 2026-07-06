// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "mdspan_utils.hpp" // mdspan_2D_in, to_mdspan

#include <cuda/std/cmath>  // cuda::std::sqrt, std::exp
#include <cuda/std/limits> // cuda::std::numeric_limits

namespace cpu {

/// CPU baseline implementation for verification
/// Performs: S = Q * K^T * softmax_scale, then softmax with causal mask, then O = S * V
inline void flash_attention_forward(mdspan_2D_in<float>  Q,
                                    mdspan_2D_in<float>  K,
                                    mdspan_2D_in<float>  V,
                                    mdspan_2D_out<float> S,
                                    mdspan_2D_out<float> O,
                                    mdspan_1D_out<float> L) {
    auto        N             = Q.extent(0);
    auto        d             = Q.extent(1);
    const float softmax_scale = 1.0f / cuda::std::sqrt(static_cast<float>(d));
    // Step 1: Matrix multiplication S = Q * K^T * softmax_scale
    // Q is N x d, K is N x d, so K^T is d x N
    // Result S is N x N
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < N; col++) {
            float sum = 0.0f;
            for (int k = 0; k < d; k++) {
                // Q(row, k) * K(col, k) (transposing K)
                sum += Q(row, k) * K(col, k);
            }
            S(row, col) = sum * softmax_scale;
        }
    }
    // Step 2: Softmax with causal masking
    // For each row, only elements 0..row are valid (causal mask: col <= row)
    for (int row = 0; row < N; row++) {
        // Find max value in valid region (0 to row inclusive)
        float max_val = -cuda::std::numeric_limits<float>::infinity();
        for (int col = 0; col <= row; col++) {
            max_val = cuda::std::max(max_val, S(row, col));
        }
        // Compute sum of exponentials in valid region
        float sum_exp = 0.0f;
        for (int col = 0; col <= row; col++) {
            sum_exp += std::exp(S(row, col) - max_val);
        }
        // Store sum in L
        L(row) = sum_exp;
        // Apply softmax: exp(x - max) / sum for valid region, 0 for invalid region
        for (int col = 0; col < N; col++) {
            S(row, col) = (col <= row) ? std::exp(S(row, col) - max_val) / sum_exp : 0.0f;
        }
    }
    // Step 3: Matrix multiplication O = S * V
    // S is N x N, V is N x d
    // Result O is N x d
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < d; col++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += S(row, k) * V(k, col);
            }
            O(row, col) = sum;
        }
    }
}

} // namespace cpu
