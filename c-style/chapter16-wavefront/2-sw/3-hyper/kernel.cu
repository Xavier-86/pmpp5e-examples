#define _CUDA_COMPILER_

#include "common.h"
#define _m (-1) // Shear factor
#define _x(x, y) (x + _m * y) // Affine transformation
#define LOG_NUM_BANKS 5
#define addr(x) (x + (x >> LOG_NUM_BANKS))

__device__ inline void initialize_tile(int* swTile, unsigned int tile_width){
    for(unsigned int row = 0; row < tile_width; row++){
        swTile[addr(row * tile_width + threadIdx.x)] = 0;
    }
    __syncthreads();
}

__device__ inline int load_n(int* sw, int r, int q, unsigned int L, int* swTile, int r_tile, int q_tile, int tile_width){
 return (r_tile == 0 || q_tile == 0) ? sw[(r - 1) * L + q] : swTile[addr((r_tile - 1) * tile_width + q_tile + _m)];
}

__device__ inline int load_w(int* sw, int r, int q, unsigned int L, int* swTile, int r_tile, int q_tile, int tile_width){
 return (q_tile == 0) ? sw[r * L + (q - 1)] : swTile[addr(r_tile * tile_width + (q_tile - 1))];
}

__device__ inline int load_nw(int* sw, int r, int q, unsigned int L, int* swTile, int r_tile, int q_tile, int tile_width){
 return (r_tile == 0 || q_tile == 0 || q_tile == 1) ? sw[(r - 1) * L + (q - 1)] : swTile[addr((r_tile - 1) * tile_width + (q_tile - 1 + _m))];
}

__device__ inline void store_tile(int* sw, int* swTile, unsigned int L, int tile_width, int tile_row, int tile_col){
    for(unsigned int row = 0; row < tile_width; row++){
        int r = tile_width * tile_row + row + 1;
        int q = tile_width * tile_col + _x(threadIdx.x, row) + 1;
        if(r < L && q < L)
            // Coalesced writes to global memory
            sw[r * L + q] = swTile[addr(row * tile_width + threadIdx.x)];
    }
}


// HyperTiles
__global__ void sw_kernel_hyper(int* sw, T* rea, T* ref, unsigned int L, unsigned int d) {

    extern __shared__ int swTile[];  // Shared memory tile
    const int tile_width = blockDim.x; // Tile width
    const int numTiles_x = (L - 1 + tile_width - 1) / tile_width; // Number of tiles in x dimension

    // Tile indices
    const int tile_row = blockIdx.x;
    const int tile_col = d - blockIdx.x * 2;

    if(tile_col >= 0 && tile_col <= numTiles_x){
        initialize_tile(swTile, tile_width);
        // Compute antidiagonals of the tile
        for(int d_tile = 0; d_tile < tile_width; d_tile++){
            int r_tile = threadIdx.x;	// Row in tile
            int r = tile_width * tile_row + r_tile + 1;	// Row in global memory
            int q_tile = d_tile;	// Column in tile 
            int q = tile_width * tile_col + _x(q_tile, r_tile) + 1;	// Column in global memory

            if(r < L && q >= 1 && q < L){ // Bound checking
                // Predecessors in the previous two antidiagonals
                int n = load_n(sw, r, q, L, swTile, r_tile, q_tile, tile_width);
                int w = load_w(sw, r, q, L, swTile, r_tile, q_tile, tile_width);
                int nw = load_nw(sw, r, q, L, swTile, r_tile, q_tile, tile_width);
                // Similarity score
                int subs_val = (rea[r-1] == ref[q-1]) ? MATCH : MISMATCH;
                // Obtain maximum and store in shared memory
                swTile[addr(r_tile * tile_width + q_tile)] = max4(0, nw + subs_val, w + DELETION, n + INSERTION);
            }
            __syncthreads(); // Thread block synchronization at the end of each antidiagonal of the tile
        }
        store_tile(sw, swTile, L, tile_width, tile_row, tile_col); // Store the tile in global memory
    }
}

cudaError_t call_sw_hyper(int threads, int* sw, T* rea, T* ref, unsigned int L) {
    int numTiles_x = (L - 1 + threads - 1) / threads; // Number of tiles in x dimension
    for(unsigned int d = 0; d < 3 * numTiles_x - 1; d++){ // Loop over antidiagonals of tiles
        unsigned int numBlocks = numTiles_x; // Blocks per antidiagonal
        // Kernel call
        sw_kernel_hyper<<<numBlocks, threads, (threads * threads + ((threads * threads) >> LOG_NUM_BANKS)) * sizeof(int)>>>(sw, rea, ref, L, d);
    }
    cudaError_t err = cudaGetLastError();
    return err;
}
