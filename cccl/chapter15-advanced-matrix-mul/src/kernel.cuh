// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "kernel_utils.cuh"
#include "mdspan_utils.hpp"

#include <cuda/std/mdspan> // cuda::std::mdspan
#include <cuda/warp>       // cuda::device::warp_shuffle_idx

inline constexpr int TileDim = 32;

template <typename L>
void matrix_multiplication_tile(mdspan_2D_in<float, L>  A,
                                mdspan_2D_in<float, L>  B,
                                mdspan_2D_out<float, L> C) {
    for (int row = 0; row < C.extent(0); ++row) {
        for (int col = 0; col < C.extent(1); ++col) {
            float sum = 0.0f;
            for (int i = 0; i < A.extent(1); ++i) {
                sum += A(row, i) * B(i, col);
            }
            C(row, col) += sum;
        }
    }
}

inline void matrix_multiplication_tiling_cpu(mdspan_2D_in<float>  A,
                                             mdspan_2D_in<float>  B,
                                             mdspan_2D_out<float> C) {
    using cuda::std::submdspan;
    auto M     = C.extent(0);
    auto N     = C.extent(1);
    auto K     = A.extent(1);
    auto slice = [](int tile_pos, int limit) {
        return slice_t{tile_pos, std::min(tile_pos + TileDim, limit)};
    };
    for (int row_tile = 0; row_tile < M; row_tile += TileDim) {
        for (int col_tile = 0; col_tile < N; col_tile += TileDim) {
            for (int k_tile = 0; k_tile < K; k_tile += TileDim) {
                auto A_tile = submdspan(A, slice(row_tile, M), slice(k_tile, K));
                auto B_tile = submdspan(B, slice(k_tile, K), slice(col_tile, N));
                auto C_tile = submdspan(C, slice(row_tile, M), slice(col_tile, N));
                matrix_multiplication_tile(A_tile, B_tile, C_tile);
            }
        }
    }
}

//------------------------------------------------------------------------------------------------
// Matrix multiplication with shared memory tiling kernel

__global__
void matrix_multiplication_smem_tiling_kernel(mdspan_2D_in<float>  A,
                                              mdspan_2D_in<float>  B,
                                              mdspan_2D_out<float> C) {
    __shared__ float A_smem[TileDim][TileDim];
    __shared__ float B_smem[TileDim][TileDim];
    auto             M   = C.extent(0);
    auto             N   = C.extent(1);
    auto             K   = A.extent(1);
    int              row = blockIdx.y * blockDim.y + threadIdx.y;
    int              col = blockIdx.x * blockDim.x + threadIdx.x;
    float            sum = 0.0f;
    for (int tile = 0; tile < K; tile += TileDim) {
        // Load tile
        A_smem[threadIdx.y][threadIdx.x] = (row < M && tile + threadIdx.x < K) //
                                               ? A(row, tile + threadIdx.x)
                                               : 0.0f;
        B_smem[threadIdx.y][threadIdx.x] = (tile + threadIdx.y < K && col < N) //
                                               ? B(tile + threadIdx.y, col)
                                               : 0.0f;
        __syncthreads();
        // Compute with tile
        #pragma unroll
        for (int i = 0; i < TileDim; ++i) {
            sum += A_smem[threadIdx.y][i] * B_smem[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C(row, col) = sum;
    }
}

//------------------------------------------------------------------------------------------------
// Common device functions

template <int BlockDim,
          typename T1,
          typename T2,
          typename E1,
          typename L1,
          typename E2,
          typename L2>
__device__ __forceinline__
void block_copy_tile(cuda::std::mdspan<T1, E1, L1> md_in, cuda::std::mdspan<T2, E2, L2> md_out) {
    constexpr int Size = md_out.size();
    #pragma unroll
    for (int sub_tile = 0; sub_tile < Size; sub_tile += BlockDim) {
        int  linear_idx     = sub_tile + threadIdx.x;
        auto row            = linear_idx / md_out.extent(1);
        auto col            = linear_idx % md_out.extent(1);
        auto is_valid_index = row < md_in.extent(0) && col < md_in.extent(1);
        md_out(row, col)    = (is_valid_index) ? md_in(row, col) : T2{};
    }
}

template <typename T, typename E1, typename L1, typename E2, typename L2>
__device__ __forceinline__
void thread_copy_tile(cuda::std::mdspan<T, E1, L1> md_in, cuda::std::mdspan<T, E2, L2> md_out) {
    static_assert(md_in.extents() == md_out.extents());
    #pragma unroll
    for (int i = 0; i < md_out.extent(0); i++) {
        #pragma unroll
        for (int j = 0; j < md_out.extent(1); j++) {
            md_out(i, j) = md_in(i, j);
        }
    }
}

template <int TileRow, int TileCol>
__host__ __device__ __forceinline__
auto     get_tile_with_bounds(mdspan_2D_in<float> md, int row, int col) {
    using extents_t = cuda::std::dextents<int, 2>;
    cuda::std::array strides{md.extent(1), 1};
    extents_t        ext{::min(TileRow, md.extent(0) - row), ::min(TileCol, md.extent(1) - col)};
    cuda::std::layout_stride::mapping mapping{ext, strides};
    return cuda::std::mdspan{&md(row, col), mapping};
}

template <int TileRow, int TileCol>
__host__ __device__ __forceinline__
auto     get_tile(mdspan_2D_out<float> md, int row, int col) {
    using extents_t = cuda::std::extents<int, TileRow, TileCol>;
    cuda::std::array                  strides{md.extent(1), 1};
    cuda::std::layout_stride::mapping mapping{extents_t{}, strides};
    return cuda::std::mdspan{&md(row, col), mapping};
}

//------------------------------------------------------------------------------------------------
// Matrix multiplication with shared memory tiling and single thread tile kernel

inline constexpr int BlockDim  = 256;

inline constexpr int TileDim_M = 128;
inline constexpr int TileDim_N = 128;
inline constexpr int TileDim_K = 8;
// A_smem[128][8]
// B_smem[8][128]
// C_smem[128][128]

namespace single_thread_tiling {

inline constexpr int ThreadTileDim_M = 8;
inline constexpr int ThreadTileDim_N = 8;
// C_regs[8][8]

inline constexpr int TilesPerBlock_X = TileDim_N / ThreadTileDim_N; // 128 / 8 = 16

//     |-----------------------------------------|
// 0:  | T0   | T1   | T2   | ...         |  T15 |
// 1:  | T16  | T17  | T18  | ...         |  T31 |
// 2:  | T32  | T33  | T34  | ...         |  T47 |
// 3:  | T48  | T49  | T50  | ...         |  T63 |
// 4:  | ...  | ...  | ...  | ...         |  ... |
// 5:  | ...  | ...  | ...  | ...         |  ... |
// 6:  | ...  | ...  | ...  | ...         |  ... |
// 7:  | T224 | T225 | T226 | ...         | T255 |
//     |-----------------------------------------|

__global__
void matrix_multiplication_single_thread_tiling_kernel(mdspan_2D_in<float>  A,
                                                       mdspan_2D_in<float>  B,
                                                       mdspan_2D_out<float> C) {
    __shared__ float A_smem[TileDim_M][TileDim_K];
    __shared__ float B_smem[TileDim_K][TileDim_N];
    int              block_start_row                          = blockIdx.y * TileDim_M;
    int              block_start_col                          = blockIdx.x * TileDim_N;
    float            C_regs[ThreadTileDim_M][ThreadTileDim_N] = {};
    auto             M                                        = C.extent(0);
    auto             N                                        = C.extent(1);
    auto             K                                        = A.extent(1);
    int              thread_start_row = (threadIdx.x / TilesPerBlock_X) * ThreadTileDim_M;
    int              thread_start_col = (threadIdx.x % TilesPerBlock_X) * ThreadTileDim_N;
    assert(M % ThreadTileDim_M == 0);
    assert(N % ThreadTileDim_N == 0);
    assert(K % TileDim_K == 0);
    // Iterate over Block tiles
    for (int tile = 0; tile < K; tile += TileDim_K) {
        auto A_tile = get_tile_with_bounds<TileDim_M, TileDim_K>(A, block_start_row, tile);
        auto B_tile = get_tile_with_bounds<TileDim_K, TileDim_N>(B, tile, block_start_col);
        block_copy_tile<BlockDim>(A_tile, to_mdspan(A_smem));
        block_copy_tile<BlockDim>(B_tile, to_mdspan(B_smem));
        __syncthreads();
        // Compute with shared memory tiles
        #pragma unroll
        for (int thread_row = 0; thread_row < ThreadTileDim_M; ++thread_row) {
            #pragma unroll
            for (int thread_col = 0; thread_col < ThreadTileDim_N; ++thread_col) {
                #pragma unroll
                for (int k = 0; k < TileDim_K; ++k) {
                    C_regs[thread_row][thread_col] += A_smem[thread_start_row + thread_row][k] *
                                                      B_smem[k][thread_start_col + thread_col];
                }
            }
        }
        __syncthreads();
    }
    // Write output tile
    auto C_thread_row = block_start_row + thread_start_row;
    auto C_thread_col = block_start_col + thread_start_col;
    if (C_thread_row < M && C_thread_col < N) {
        auto C_tile = get_tile<ThreadTileDim_M, ThreadTileDim_N>(C, C_thread_row, C_thread_col);
        thread_copy_tile(to_mdspan(C_regs), C_tile);
    }
}

} // namespace single_thread_tiling

//------------------------------------------------------------------------------------------------
// Matrix multiplication with tiling and multiple registers kernel

namespace multiple_thread_tiling {

inline constexpr int ThreadTileDim_M = 4;
inline constexpr int ThreadTileDim_N = 4;

inline constexpr int TilesPerBlock_Y = TileDim_M / ThreadTileDim_M;            // 128 / 4 = 32
inline constexpr int TilesPerBlock_X = TileDim_N / ThreadTileDim_N;            // 128 / 4 = 32
inline constexpr int TilesPerBlock   = TilesPerBlock_X * TilesPerBlock_Y;      // 32 * 32 = 1024
                                                                               //
inline constexpr int TilesPerThreads  = TilesPerBlock / BlockDim;              // 1024 / 256 = 4
inline constexpr int TilesPerThread_X = 2;                                     //
inline constexpr int TilesPerThread_Y = TilesPerThreads / TilesPerThread_X;    // 4 / 2 = 2
                                                                               //
inline constexpr int PartitionSize_Y = TileDim_M / TilesPerThread_Y;           // 128 / 2 = 64
inline constexpr int PartitionSize_X = TileDim_N / TilesPerThread_X;           // 128 / 2 = 64
                                                                               //
inline constexpr int TilesPerPartition_X = TilesPerBlock_X / TilesPerThread_X; // 32 / 2 = 16

//       [0,0] [0,1] [0,2] [0,3]
//  T_i: [1,0] [1,1] [1,2] [1,3]
//       [2,0] [2,1] [2,2] [2,3]
//       [3,0] [3,1] [3,2] [3,3]
//
//     |            <-- partition -->            ||              <-- partition -->          |
//     |-----------------------------------------||-----------------------------------------|
// 0:  | T0   | T1   | T2   | ...         |  T15 || T0   | T1   | T2   | ...         |  T15 |
// 1:  | T16  | T17  | T18  | ...         |  T31 || T16  | T17  | T18  | ...         |  T31 |
// 2:  | T32  | T33  | T34  | ...         |  T47 || T32  | T33  | T34  | ...         |  T47 |
// 3:  | T48  | T49  | T50  | ...         |  T63 || T48  | T49  | T50  | ...         |  T63 |
// 4:  | ...  | ...  | ...  | ...         |  ... || ...  | ...  | ...  | ...         |  ... |
// 5:  | ...  | ...  | ...  | ...         |  ... || ...  | ...  | ...  | ...         |  ... |
// 6:  | ...  | ...  | ...  | ...         |  ... || ...  | ...  | ...  | ...         |  ... |
// 7:  | T224 | T225 | T226 | ...         | T255 || T224 | T225 | T226 | ...         | T255 |
//     |-----------------------------------------||-----------------------------------------|
// 8:  | T0   | T1   | T2   | ...         |  T15 || T0   | T1   | T2   | ...         |  T15 |
// 9:  | T16  | T17  | T18  | ...         |  T31 || T16  | T17  | T18  | ...         |  T31 |
// 10: | T32  | T33  | T34  | ...         |  T47 || T32  | T33  | T34  | ...         |  T47 |
// 11: | T48  | T49  | T50  | ...         |  T63 || T48  | T49  | T50  | ...         |  T63 |
// 12: | ...  | ...  | ...  | ...         |  ... || ...  | ...  | ...  | ...         |  ... |
// 13: | ...  | ...  | ...  | ...         |  ... || ...  | ...  | ...  | ...         |  ... |
// 14: | ...  | ...  | ...  | ...         |  ... || ...  | ...  | ...  | ...         |  ... |
// 15: | T224 | T225 | T226 | ...         | T255 || T224 | T225 | T226 | ...         | T255 |
//     |-----------------------------------------||-----------------------------------------|

__global__
void matrix_multiplication_multiple_thread_tiling_kernel(mdspan_2D_in<float>  A,
                                                         mdspan_2D_in<float>  B,
                                                         mdspan_2D_out<float> C) {
    __shared__ float A_smem[TileDim_M][TileDim_K];
    __shared__ float B_smem[TileDim_K][TileDim_N];
    // Initialize
    float sum[TilesPerThread_Y][TilesPerThread_X][ThreadTileDim_M][ThreadTileDim_N] = {};
    int   block_start_row = blockIdx.y * TileDim_M;
    int   block_start_col = blockIdx.x * TileDim_N;
    //                                                   e.g. T18: 1  (18 / 16 = 1)
    int thread_tile_pos_y = (threadIdx.x / TilesPerPartition_X) * ThreadTileDim_M;
    //                                                   e.g. T18: 2  (18 % 16 = 2)
    int  thread_tile_pos_x = (threadIdx.x % TilesPerPartition_X) * ThreadTileDim_N;
    auto M                 = C.extent(0);
    auto N                 = C.extent(1);
    auto K                 = A.extent(1);
    assert(M % ThreadTileDim_M == 0);
    assert(N % ThreadTileDim_N == 0);
    assert(K % TileDim_K == 0);
    // Iterate over Block tiles
    for (int tile = 0; tile < K; tile += TileDim_K) {
        auto A_tile = get_tile_with_bounds<TileDim_M, TileDim_K>(A, block_start_row, tile);
        auto B_tile = get_tile_with_bounds<TileDim_K, TileDim_N>(B, tile, block_start_col);
        block_copy_tile<BlockDim>(A_tile, to_mdspan(A_smem));
        block_copy_tile<BlockDim>(B_tile, to_mdspan(B_smem));
        __syncthreads();
        // Compute with shared memory tiles
        // In the first two loops, we iterate over the shared memory tiles assigned to each
        // thread. The two inner-most loops iterate over the elements of a thread tile.
        #pragma unroll
        for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
            #pragma unroll
            for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
                auto start_row_pos = thread_tile_pos_y + thread_tile_y * PartitionSize_Y;
                auto start_col_pos = thread_tile_pos_x + thread_tile_x * PartitionSize_X;
                #pragma unroll
                for (int thread_row = 0; thread_row < ThreadTileDim_M; ++thread_row) {
                    #pragma unroll
                    for (int thread_col = 0; thread_col < ThreadTileDim_N; ++thread_col) {
                        #pragma unroll
                        for (int k = 0; k < TileDim_K; ++k) {
                            sum[thread_tile_y][thread_tile_x][thread_row][thread_col] +=
                                A_smem[start_row_pos + thread_row][k] *
                                B_smem[k][start_col_pos + thread_col];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    // Write output tile
    #pragma unroll
    for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
        #pragma unroll
        for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
            auto thread_start_row = thread_tile_pos_y + thread_tile_y * PartitionSize_Y;
            auto thread_start_col = thread_tile_pos_x + thread_tile_x * PartitionSize_X;
            auto C_tile_row       = block_start_row + thread_start_row;
            auto C_tile_col       = block_start_col + thread_start_col;
            if (C_tile_row < M && C_tile_col < N) {
                auto C_tile = get_tile<ThreadTileDim_M, ThreadTileDim_N>(C, C_tile_row, C_tile_col);
                thread_copy_tile(to_mdspan(sum[thread_tile_y][thread_tile_x]), C_tile);
            }
        }
    }
}

//------------------------------------------------------------------------------------------------
// Matrix multiplication with tiling and registers reuse kernel

__global__
void matrix_multiplication_multiple_thread_tiling_register_reuse_kernel(mdspan_2D_in<float>  A,
                                                                        mdspan_2D_in<float>  B,
                                                                        mdspan_2D_out<float> C) {
    __shared__ float A_smem[TileDim_M][TileDim_K];
    __shared__ float B_smem[TileDim_K][TileDim_N];
    // Initialize
    float sum[TilesPerThread_Y][TilesPerThread_X][ThreadTileDim_M][ThreadTileDim_N] = {};
    int   block_start_row = blockIdx.y * TileDim_M;
    int   block_start_col = blockIdx.x * TileDim_N;
    //                                                   e.g. T18: 1  (18 / 16 = 1)
    int thread_tile_pos_y = (threadIdx.x / TilesPerPartition_X) * ThreadTileDim_M;
    //                                                   e.g. T18: 2  (18 % 16 = 2)
    int  thread_tile_pos_x = (threadIdx.x % TilesPerPartition_X) * ThreadTileDim_N;
    auto M                 = C.extent(0);
    auto N                 = C.extent(1);
    auto K                 = A.extent(1);
    assert(M % ThreadTileDim_M == 0);
    assert(N % ThreadTileDim_N == 0);
    assert(K % TileDim_K == 0);
    // Iterate over Block tiles
    for (int tile = 0; tile < K; tile += TileDim_K) {
        auto A_tile = get_tile_with_bounds<TileDim_M, TileDim_K>(A, block_start_row, tile);
        auto B_tile = get_tile_with_bounds<TileDim_K, TileDim_N>(B, tile, block_start_col);
        block_copy_tile<BlockDim>(A_tile, to_mdspan(A_smem));
        block_copy_tile<BlockDim>(B_tile, to_mdspan(B_smem));
        __syncthreads();
        // Compute with shared memory tiles
        float A_warp_regs[ThreadTileDim_M];
        float B_warp_regs[ThreadTileDim_N];
        #pragma unroll
        for (int k = 0; k < TileDim_K; ++k) {
            #pragma unroll
            for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
                auto start_row_pos = thread_tile_pos_y + thread_tile_y * PartitionSize_Y;
                // Load A tile to registers
                #pragma unroll
                for (int thread_row = 0; thread_row < ThreadTileDim_M; ++thread_row) {
                    A_warp_regs[thread_row] = A_smem[start_row_pos + thread_row][k];
                }
                #pragma unroll
                for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
                    auto start_col_pos = thread_tile_pos_x + thread_tile_x * PartitionSize_X;
                    // Load B tile to registers
                    #pragma unroll
                    for (int thread_col = 0; thread_col < ThreadTileDim_N; ++thread_col) {
                        B_warp_regs[thread_col] = B_smem[k][start_col_pos + thread_col];
                    }

                    // Compute with register tiles
                    #pragma unroll
                    for (int thread_row = 0; thread_row < ThreadTileDim_M; ++thread_row) {
                        #pragma unroll
                        for (int thread_col = 0; thread_col < ThreadTileDim_N; ++thread_col) {
                            sum[thread_tile_y][thread_tile_x][thread_row][thread_col] +=
                                A_warp_regs[thread_row] * B_warp_regs[thread_col];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
// Write output tile
    #pragma unroll
    for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
        #pragma unroll
        for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
            auto start_row_pos = thread_tile_pos_y + thread_tile_y * PartitionSize_Y;
            auto start_col_pos = thread_tile_pos_x + thread_tile_x * PartitionSize_X;
            auto C_tile_row    = block_start_row + start_row_pos;
            auto C_tile_col    = block_start_col + start_col_pos;
            if (C_tile_row < M && C_tile_col < N) {
                auto C_tile = get_tile<ThreadTileDim_M, ThreadTileDim_N>(C, C_tile_row, C_tile_col);
                thread_copy_tile(to_mdspan(sum[thread_tile_y][thread_tile_x]), C_tile);
            }
        }
    }
}

} // namespace multiple_thread_tiling

//------------------------------------------------------------------------------------------------
// Matrix multiplication with warp tiling

namespace warp_tiling {

inline constexpr int NumWarps                = BlockDim / WarpSize; // 256 / 32 = 8

inline constexpr int WarpTilesPerBlock_X     = 4;
inline constexpr int WarpTilesPerBlock_Y     = NumWarps / WarpTilesPerBlock_X; // 8 / 4 = 2

inline constexpr int WarpTileDim_M           = TileDim_M / WarpTilesPerBlock_Y; // 128 / 2 = 64
inline constexpr int WarpTileDim_N           = TileDim_N / WarpTilesPerBlock_X; // 128 / 4 = 32

inline constexpr int ThreadTileDim_M         = 4;
inline constexpr int ThreadTileDim_N         = 4;

inline constexpr int TilesPerWarp_Y          = WarpTileDim_M / ThreadTileDim_M; // 64 / 4 = 16
inline constexpr int TilesPerWarp_X          = WarpTileDim_N / ThreadTileDim_N; // 32 / 4 = 8
inline constexpr int TilesPerWarp            = TilesPerWarp_X * TilesPerWarp_Y; // 8 * 16 = 128

inline constexpr int TilesPerThreads         = TilesPerWarp / WarpSize;            // 128 / 32 = 4
inline constexpr int TilesPerThread_X        = 2;                                  //
inline constexpr int TilesPerThread_Y        = TilesPerThreads / TilesPerThread_X; // 4 / 2 = 2

inline constexpr int WarpPartitionSize_Y     = WarpTileDim_M / TilesPerThread_Y; // 64 / 2 = 32
inline constexpr int WarpPartitionSize_X     = WarpTileDim_N / TilesPerThread_X; // 32 / 2 = 16

inline constexpr int TilesPerWarpPartition_X = TilesPerWarp_X / TilesPerThread_X; // 8 / 2 = 4
//            TilesPerWarpPartition_Y = TilesPerWarp_Y / TilesPerThread_Y; // 16 / 2 = 8

//       [0,0] [0,1] [0,2] [0,3]
//  T_i: [1,0] [1,1] [1,2] [1,3]
//       [2,0] [2,1] [2,2] [2,3]
//       [3,0] [3,1] [3,2] [3,3]
//
//     |  <-- Block Tile -->   |
//     |-----------------------|
//     | W0  | W1  | W2  |  W3 |
//     | W4  | W5  | W6  |  W7 |
//
//  W_i: 64 x 32
//
//     |     <-- warp partition -->    ||     <-- warp partition -->    |
//     |-------------------------------||-------------------------------|
// 0:  |  T0   |  T1   |  T2   |  T3   ||  T0   |  T1   |  T2   |  T3   |
// 1:  |  T4   |  T5   |  T6   |  T7   ||  T4   |  T5   |  T6   |  T7   |
// 2:  |  T8   |  T9   |  T10  |  T11  ||  T8   |  T9   |  T10  |  T11  |
// 3:  |  T12  |  T13  |  T14  |  T15  ||  T12  |  T13  |  T14  |  T15  |
// 4:  |  T16  |  T17  |  T18  |  T19  ||  T16  |  T17  |  T18  |  T19  |
// 5:  |  T20  |  T21  |  T22  |  T23  ||  T20  |  T21  |  T22  |  T23  |
// 6:  |  T24  |  T25  |  T26  |  T27  ||  T24  |  T25  |  T26  |  T27  |
// 7:  |  T28  |  T29  |  T30  |  T31  ||  T28  |  T29  |  T30  |  T31  |
//     |-------------------------------||-------------------------------|
// 8:  |  T0   |  T1   |  T2   |  T3   ||  T0   |  T1   |  T2   |  T3   |
// 9:  |  T4   |  T5   |  T6   |  T7   ||  T4   |  T5   |  T6   |  T7   |
// 10: |  T8   |  T9   |  T10  |  T11  ||  T8   |  T9   |  T10  |  T11  |
// 11: |  T12  |  T13  |  T14  |  T15  ||  T12  |  T13  |  T14  |  T15  |
// 12: |  T16  |  T17  |  T18  |  T19  ||  T16  |  T17  |  T18  |  T19  |
// 13: |  T20  |  T21  |  T22  |  T23  ||  T20  |  T21  |  T22  |  T23  |
// 14: |  T24  |  T25  |  T26  |  T27  ||  T24  |  T25  |  T26  |  T27  |
// 15: |  T28  |  T29  |  T30  |  T31  ||  T28  |  T29  |  T30  |  T31  |
//     |-------------------------------||-------------------------------|

__global__
void matrix_multiplication_warp_tiling_kernel(mdspan_2D_in<float>  A,
                                              mdspan_2D_in<float>  B,
                                              mdspan_2D_out<float> C) {
    __shared__ float A_smem[TileDim_M][TileDim_K];
    __shared__ float B_smem[TileDim_K][TileDim_N];
    // Initialize
    float sum[TilesPerThread_Y][TilesPerThread_X][ThreadTileDim_M][ThreadTileDim_N] = {};
    // sizes
    auto M = C.extent(0);
    auto N = C.extent(1);
    auto K = A.extent(1);
    assert(M % ThreadTileDim_M == 0);
    assert(N % ThreadTileDim_N == 0);
    assert(K % TileDim_K == 0);
    // Compute with shared memory tiles
    int  block_start_row = blockIdx.y * TileDim_M;
    int  block_start_col = blockIdx.x * TileDim_N;
    auto warp_idx_y      = warp_id() / WarpTilesPerBlock_X;
    auto warp_idx_x      = warp_id() % WarpTilesPerBlock_X;
    auto warp_start_row  = warp_idx_y * WarpTileDim_M;
    auto warp_start_col  = warp_idx_x * WarpTileDim_N;
    auto lane            = lane_id();
    auto lane_row        = (lane / TilesPerWarpPartition_X) * ThreadTileDim_M;
    auto lane_col        = (lane % TilesPerWarpPartition_X) * ThreadTileDim_N;
    // Iterate over Block tiles
    for (int tile = 0; tile < K; tile += TileDim_K) {
        auto A_tile = get_tile_with_bounds<TileDim_M, TileDim_K>(A, block_start_row, tile);
        auto B_tile = get_tile_with_bounds<TileDim_K, TileDim_N>(B, tile, block_start_col);
        block_copy_tile<BlockDim>(A_tile, to_mdspan(A_smem));
        block_copy_tile<BlockDim>(B_tile, to_mdspan(B_smem));
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TileDim_K; ++k) {
            // Load A and B strips to warp registers
            constexpr auto StripSize_A = WarpTileDim_M / WarpSize;
            constexpr auto StripSize_B = WarpTileDim_N / WarpSize;
            float          A_warp_regs[StripSize_A];
            float          B_warp_regs[StripSize_B];
            #pragma unroll
            for (int sub_strip = 0; sub_strip < StripSize_A; ++sub_strip) {
                A_warp_regs[sub_strip] = A_smem[warp_start_row + sub_strip * WarpSize + lane][k];
            }
            #pragma unroll
            for (int sub_strip = 0; sub_strip < StripSize_B; ++sub_strip) {
                B_warp_regs[sub_strip] = B_smem[k][warp_start_col + sub_strip * WarpSize + lane];
            }
            __syncthreads();
            // Compute with warp register strips
            #pragma unroll
            for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
                #pragma unroll
                for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
                    auto thread_start_row = thread_tile_y * WarpPartitionSize_Y + lane_row;
                    auto thread_start_col = thread_tile_x * WarpPartitionSize_X + lane_col;
                    #pragma unroll
                    for (int thread_row = 0; thread_row < ThreadTileDim_M; ++thread_row) {
                        auto  warp_row     = thread_start_row + thread_row;
                        auto  sub_strip_A  = warp_row / WarpSize;
                        auto  src_thread_A = warp_row % WarpSize;
                        float a = cuda::device::warp_shuffle_idx(A_warp_regs[sub_strip_A],
                                                                 src_thread_A);
                        #pragma unroll
                        for (int thread_col = 0; thread_col < ThreadTileDim_N; ++thread_col) {
                            auto  warp_col     = thread_start_col + thread_col;
                            auto  src_thread_B = warp_col % WarpSize;
                            auto  sub_strip_B  = warp_col / WarpSize;
                            float b = cuda::device::warp_shuffle_idx(B_warp_regs[sub_strip_B],
                                                                     src_thread_B);
                            sum[thread_tile_y][thread_tile_x][thread_row][thread_col] += a * b;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    // Write output tile
    #pragma unroll
    for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
        #pragma unroll
        for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
            auto thread_start_row = thread_tile_y * WarpPartitionSize_Y + lane_row;
            auto thread_start_col = thread_tile_x * WarpPartitionSize_X + lane_col;
            auto C_tile_row       = block_start_row + warp_start_row + thread_start_row;
            auto C_tile_col       = block_start_col + warp_start_col + thread_start_col;
            if (C_tile_row < M && C_tile_col < N) {
                auto C_tile = get_tile<ThreadTileDim_M, ThreadTileDim_N>(C, C_tile_row, C_tile_col);
                thread_copy_tile(to_mdspan(sum[thread_tile_y][thread_tile_x]), C_tile);
            }
        }
    }
}

//------------------------------------------------------------------------------------------------
// Matrix multiplication with warp and thread tiling

template <typename T, typename E1, typename E2, typename E3, typename L1, typename L2, typename L3>
__device__ __forceinline__
void block_matrix_multiplication(cuda::std::mdspan<T, E1, L1> A_smem,
                                 cuda::std::mdspan<T, E2, L2> B_smem,
                                 cuda::std::mdspan<T, E3, L3> sum) {
    auto warp_idx_y     = warp_id() / WarpTilesPerBlock_X;
    auto warp_idx_x     = warp_id() % WarpTilesPerBlock_X;
    auto warp_start_row = warp_idx_y * WarpTileDim_M;
    auto warp_start_col = warp_idx_x * WarpTileDim_N;
    auto lane           = lane_id();
    auto lane_row       = (lane / TilesPerWarpPartition_X) * ThreadTileDim_M;
    auto lane_col       = (lane % TilesPerWarpPartition_X) * ThreadTileDim_N;
    #pragma unroll
    for (int k = 0; k < TileDim_K; ++k) {
        // Load A and B strips to warp registers
        constexpr auto StripSize_A = WarpTileDim_M / WarpSize;
        constexpr auto StripSize_B = WarpTileDim_N / WarpSize;
        float          A_warp_regs[StripSize_A];
        float          B_warp_regs[StripSize_B];
        #pragma unroll
        for (int sub_strip = 0; sub_strip < StripSize_A; ++sub_strip) {
            A_warp_regs[sub_strip] = A_smem(warp_start_row + sub_strip * WarpSize + lane, k);
        }
        #pragma unroll
        for (int sub_strip = 0; sub_strip < StripSize_B; ++sub_strip) {
            B_warp_regs[sub_strip] = B_smem(k, warp_start_col + sub_strip * WarpSize + lane);
        }
        __syncthreads();
        // Compute with warp register strips
        #pragma unroll
        for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
            auto thread_start_row = thread_tile_y * WarpPartitionSize_Y + lane_row;
            // Load A tile to registers
            float A_regs[ThreadTileDim_M];
            #pragma unroll
            for (int thread_row = 0; thread_row < ThreadTileDim_M; ++thread_row) {
                auto warp_row     = thread_start_row + thread_row;
                auto sub_strip_A  = warp_row / WarpSize;
                auto src_thread_A = warp_row % WarpSize;
                A_regs[thread_row] =
                    cuda::device::warp_shuffle_idx(A_warp_regs[sub_strip_A], src_thread_A).data;
            }
            #pragma unroll
            for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
                auto thread_start_col = thread_tile_x * WarpPartitionSize_X + lane_col;
                // Load B tile to registers
                float B_regs[ThreadTileDim_N];
                #pragma unroll
                for (int thread_col = 0; thread_col < ThreadTileDim_N; ++thread_col) {
                    auto warp_col      = thread_start_col + thread_col;
                    auto sub_strip_B   = warp_col / WarpSize;
                    auto src_thread_B  = warp_col % WarpSize;
                    B_regs[thread_col] = cuda::device::warp_shuffle_idx(B_warp_regs[sub_strip_B],
                                                                        src_thread_B);
                }
                // Compute with register tiles
                #pragma unroll
                for (int thread_row = 0; thread_row < ThreadTileDim_M; ++thread_row) {
                    #pragma unroll
                    for (int thread_col = 0; thread_col < ThreadTileDim_N; ++thread_col) {
                        sum(thread_tile_y, thread_tile_x, thread_row,
                            thread_col) += A_regs[thread_row] * B_regs[thread_col];
                    }
                }
            }
        }
    }
}

__global__
void matrix_multiplication_warp_thread_tiling_kernel(mdspan_2D_in<float>  A,
                                                     mdspan_2D_in<float>  B,
                                                     mdspan_2D_out<float> C) {
    __shared__ float A_smem[TileDim_M][TileDim_K];
    __shared__ float B_smem[TileDim_K][TileDim_N];
    float            sum[TilesPerThread_Y][TilesPerThread_X][ThreadTileDim_M][ThreadTileDim_N] = {};

    auto M = C.extent(0);
    auto N = C.extent(1);
    auto K = A.extent(1);
    assert(M % ThreadTileDim_M == 0);
    assert(N % ThreadTileDim_N == 0);
    assert(K % TileDim_K == 0);
    // Compute with shared memory tiles
    int block_start_row = blockIdx.y * TileDim_M;
    int block_start_col = blockIdx.x * TileDim_N;
    // Iterate over Block tiles
    for (int tile = 0; tile < K; tile += TileDim_K) {
        auto A_tile = get_tile_with_bounds<TileDim_M, TileDim_K>(A, block_start_row, tile);
        auto B_tile = get_tile_with_bounds<TileDim_K, TileDim_N>(B, tile, block_start_col);
        block_copy_tile<BlockDim>(A_tile, to_mdspan(A_smem));
        block_copy_tile<BlockDim>(B_tile, to_mdspan(B_smem));
        __syncthreads();
        block_matrix_multiplication(to_mdspan(A_smem), to_mdspan(B_smem), to_mdspan(sum));
        __syncthreads();
    }
    //  Write output tile
    auto warp_idx_y     = warp_id() / WarpTilesPerBlock_X;
    auto warp_idx_x     = warp_id() % WarpTilesPerBlock_X;
    auto warp_start_row = warp_idx_y * WarpTileDim_M;
    auto warp_start_col = warp_idx_x * WarpTileDim_N;
    auto lane           = lane_id();
    auto lane_row       = (lane / TilesPerWarpPartition_X) * ThreadTileDim_M;
    auto lane_col       = (lane % TilesPerWarpPartition_X) * ThreadTileDim_N;
    #pragma unroll
    for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
        #pragma unroll
        for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
            auto thread_start_row = thread_tile_y * WarpPartitionSize_Y + lane_row;
            auto thread_start_col = thread_tile_x * WarpPartitionSize_X + lane_col;
            auto C_tile_row       = block_start_row + warp_start_row + thread_start_row;
            auto C_tile_col       = block_start_col + warp_start_col + thread_start_col;
            if (C_tile_row < M && C_tile_col < N) {
                auto C_tile = get_tile<ThreadTileDim_M, ThreadTileDim_N>(C, C_tile_row, C_tile_col);
                thread_copy_tile(to_mdspan(sum[thread_tile_y][thread_tile_x]), C_tile);
            }
        }
    }
}

//------------------------------------------------------------------------------------------------
// Matrix multiplication with software pipelining

__global__
void matrix_multiplication_software_pipelining_kernel(mdspan_2D_in<float>  A,
                                                      mdspan_2D_in<float>  B,
                                                      mdspan_2D_out<float> C) {
    __shared__ float A1_smem[TileDim_M][TileDim_K + 1]; // +1 for bank conflicts
    __shared__ float A2_smem[TileDim_M][TileDim_K + 1]; // +1 for bank conflicts
    __shared__ float B1_smem[TileDim_K][TileDim_N];
    __shared__ float B2_smem[TileDim_K][TileDim_N];
    auto             A_curr_smem = to_padded_mdspan<1>(A1_smem);
    auto             A_next_smem = to_padded_mdspan<1>(A2_smem);
    auto             B_curr_smem = to_mdspan(B1_smem);
    auto             B_next_smem = to_mdspan(B2_smem);
    float            sum[TilesPerThread_Y][TilesPerThread_X][ThreadTileDim_M][ThreadTileDim_N] = {};
    auto             M               = C.extent(0);
    auto             N               = C.extent(1);
    auto             K               = A.extent(1);
    int              block_start_row = blockIdx.y * TileDim_M;
    int              block_start_col = blockIdx.x * TileDim_N;
    // prefetch first tile
    auto A_tile = get_tile_with_bounds<TileDim_M, TileDim_K>(A, block_start_row, 0);
    auto B_tile = get_tile_with_bounds<TileDim_K, TileDim_N>(B, 0, block_start_col);
    block_copy_tile<BlockDim>(A_tile, A_curr_smem);
    block_copy_tile<BlockDim>(B_tile, B_curr_smem);
    __syncthreads();

    // Iterate over Block tiles (skipping the first one)
    for (int next_tile = TileDim_K; next_tile < K; next_tile += TileDim_K) {
        // Compute with current iteration shared memory tiles
        block_matrix_multiplication(A_curr_smem, B_curr_smem, to_mdspan(sum));

        auto A_tile = get_tile_with_bounds<TileDim_M, TileDim_K>(A, block_start_row, next_tile);
        auto B_tile = get_tile_with_bounds<TileDim_K, TileDim_N>(B, next_tile, block_start_col);
        block_copy_tile<BlockDim>(A_tile, A_next_smem);
        block_copy_tile<BlockDim>(B_tile, B_next_smem);
        __syncthreads();
        // Swap double buffers
        cuda::std::swap(A_curr_smem, A_next_smem);
        cuda::std::swap(B_curr_smem, B_next_smem);
    }
    // Compute with last iteration shared memory tiles
    block_matrix_multiplication(A_curr_smem, B_curr_smem, to_mdspan(sum));

    auto warp_idx_y     = warp_id() / WarpTilesPerBlock_X;
    auto warp_idx_x     = warp_id() % WarpTilesPerBlock_X;
    auto warp_start_row = warp_idx_y * WarpTileDim_M;
    auto warp_start_col = warp_idx_x * WarpTileDim_N;
    auto lane           = lane_id();
    auto lane_row       = (lane / TilesPerWarpPartition_X) * ThreadTileDim_M;
    auto lane_col       = (lane % TilesPerWarpPartition_X) * ThreadTileDim_N;
    // Write output tile
    #pragma unroll
    for (int thread_tile_y = 0; thread_tile_y < TilesPerThread_Y; ++thread_tile_y) {
        #pragma unroll
        for (int thread_tile_x = 0; thread_tile_x < TilesPerThread_X; ++thread_tile_x) {
            auto thread_start_row = thread_tile_y * WarpPartitionSize_Y + lane_row;
            auto thread_start_col = thread_tile_x * WarpPartitionSize_X + lane_col;
            auto C_tile_row       = block_start_row + warp_start_row + thread_start_row;
            auto C_tile_col       = block_start_col + warp_start_col + thread_start_col;
            if (C_tile_row < M && C_tile_col < N) {
                auto C_tile = get_tile<ThreadTileDim_M, ThreadTileDim_N>(C, C_tile_row, C_tile_col);
                thread_copy_tile(to_mdspan(sum[thread_tile_y][thread_tile_x]), C_tile);
            }
        }
    }
}

} // namespace warp_tiling
