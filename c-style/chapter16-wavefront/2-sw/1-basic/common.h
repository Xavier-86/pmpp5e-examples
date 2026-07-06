#ifndef _COMMON_H_
#define _COMMON_H_
#include <stdio.h>
#include <assert.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE   32

#define MATCH       3
#define MISMATCH    (-3)
#define INSERTION   (-2)
#define DELETION    (-2)

#ifndef CHAR
#define CHAR 1
#endif

#if CHAR
#define T unsigned char
#else
#define T int
#endif

typedef struct {
    T x;
    T y;
    T z;
} XYZ;

void run_sw(int* sw_out, T* rea_in, T* ref_in, unsigned int length);
cudaError_t call_sw_basic(int threads, int* sw_out, T* rea_in, T* ref_in, unsigned int L);
cudaError_t call_sw_square(int threads, int* sw_out, T* rea_in, T* ref_in, unsigned int L);
cudaError_t call_sw_hyper(int threads, int* sw_out, T* rea_in, T* ref_in, unsigned int L);

#ifdef _CUDA_COMPILER_
__device__ 
#endif
inline int max4(int a, int b, int c, int d){
    int m = a;
	if(m < b) m = b;
	if(m < c) m = c;
	if(m < d) m = d;
    return m;
}

#define divceil(n, m) (((n)-1) / (m) + 1)

#define CUDA_ERR()                                                                                                     \
    if(cudaStatus != cudaSuccess) {                                                                                    \
        fprintf(stderr, "CUDA error: %s\n at %s, %d\n", cudaGetErrorString(cudaStatus), __FILE__, __LINE__);           \
        exit(-1);                                                                                                      \
    }


#endif
