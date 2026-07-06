// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

inline constexpr int FilterSize    = 3; // Height and width of convolution filter: K
inline constexpr int Filter2DSize  = FilterSize * FilterSize;
inline constexpr int Channels      = 3; // Number of input feature maps: C
inline constexpr int BatchSize     = 4; // Batch size: N
inline constexpr int NumOutputMaps = 2; // Number of output feature maps: M
