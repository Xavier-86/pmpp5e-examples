// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdio>             // fprintf
#include <cstdlib>            // exit
#include <cuda_runtime_api.h> // cudaGetErrorString

#define CHECK_HOST(CONDITION, MESSAGE)                                                             \
    do {                                                                                           \
        if (!(CONDITION)) {                                                                        \
            std::fprintf(stderr, "Host error at %s:%d: %s\n\tFAILED condition: %s\n", __FILE__,    \
                         __LINE__, MESSAGE, #CONDITION);                                           \
            std::exit(EXIT_FAILURE);                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_CUDA_ERROR(CALL)                                                                     \
    do {                                                                                           \
        cudaError_t err = (CALL);                                                                  \
        if (err != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n\tFAILED call: %s\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(err), #CALL);                                \
            std::exit(EXIT_FAILURE);                                                               \
        }                                                                                          \
    } while (0)
