// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include <cuda/std/limits> // cuda::std::numeric_limits
#include <cuda/std/span>   // cuda::std::span

template <typename idx_t>
struct CSRGraphView {
    int                    num_vertices, num_edges;
    cuda::std::span<idx_t> src_offsets;
    cuda::std::span<idx_t> dst;
};

using csr_graph_view_t          = CSRGraphView<int>;

inline constexpr auto Unvisited = cuda::std::numeric_limits<int>::max();
