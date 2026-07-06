// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include <cuda/std/span>

inline constexpr int      WarpSize     = 32;
inline constexpr unsigned AllLanesMask = 0xFFFFFFFF;

__device__ __forceinline__
int lane_id() { return threadIdx.x % WarpSize; }

__device__ __forceinline__
int warp_id() { return threadIdx.x / WarpSize; }
