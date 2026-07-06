
#ifndef _COMMON_H_
#define _COMMON_H_

#include <cuda.h>
#include <cuda_runtime.h>

cudaError_t llm_forward_baseline(float* S, float* O, float* L, float* Q, float* K, float* V, int N, int d);

#define PRINT 0
#define PRINT_ALL 0

#define NEG_INFINITY __int_as_float(0xff800000)

#define WARP_SIZE 32
constexpr int block_size = 512;
constexpr int n_warps = block_size / WARP_SIZE;
constexpr int B_r = 32;
constexpr int B_c = 32;
constexpr int d = 128;
constexpr int B_r_warp = B_r / n_warps;
constexpr int d_size = d > WARP_SIZE ? d / WARP_SIZE : 1;

#define LOG_NUM_BANKS 5
#define addr(x) (x + (x >> LOG_NUM_BANKS))

// Allocation error checking
#define ERR_1(v1)                                                                                                      \
    if(v1 == NULL) {                                                                                                   \
        fprintf(stderr, "Allocation error at %s, %d\n", __FILE__, __LINE__);                                           \
        exit(-1);                                                                                                      \
    }
#define ERR_2(v1,v2) ERR_1(v1) ERR_1(v2)
#define ERR_3(v1,v2,v3) ERR_2(v1,v2) ERR_1(v3)
#define ERR_4(v1,v2,v3,v4) ERR_3(v1,v2,v3) ERR_1(v4)
#define ERR_5(v1,v2,v3,v4,v5) ERR_4(v1,v2,v3,v4) ERR_1(v5)
#define ERR_6(v1,v2,v3,v4,v5,v6) ERR_5(v1,v2,v3,v4,v5) ERR_1(v6)
#define GET_ERR_MACRO(_1,_2,_3,_4,_5,_6,NAME,...) NAME
#define ALLOC_ERR(...) GET_ERR_MACRO(__VA_ARGS__,ERR_6,ERR_5,ERR_4,ERR_3,ERR_2,ERR_1)(__VA_ARGS__)

#define CUDA_ERR()                                                                                                     \
    if(cudaStatus != cudaSuccess) {                                                                                    \
        fprintf(stderr, "CUDA error: %s\n at %s, %d\n", cudaGetErrorString(cudaStatus), __FILE__, __LINE__);           \
        exit(-1);                                                                                                      \
    }

#endif
