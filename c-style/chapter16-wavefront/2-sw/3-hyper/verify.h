#ifndef _VERIFY_H_
#define _VERIFY_H_

#include "common.h"
#include "timer.h"
#include <math.h>
#include <string.h>

// CPU baseline implementation for Smith-Waterman
inline void run_sw_cpu(int* sw, T* rea, T* ref, unsigned int L) {
    for(int r = 1; r < L; r++) {
        for(int q = 1; q < L; q++) {
            int n = sw[(r - 1) * L + q];
            int w = sw[r * L + q - 1];
            int nw = sw[(r - 1) * L + q - 1];
            
            int subs_val = (rea[r-1] == ref[q-1]) ? MATCH : MISMATCH;

            sw[r * L + q] = max4(0, nw + subs_val, w + DELETION, n + INSERTION);
        }
    }
}

inline int compare_output(int *gpu_out, int *cpu_out, unsigned int L) {
    for(unsigned int i = 0; i < L; i++) {
        for(unsigned int j = 0; j < L; j++) {
            if(gpu_out[i * L + j] != cpu_out[i * L + j]){
                printf("%sTest failed at [%d][%d]: GPU=%d, CPU=%d%s\n", 
                       RED, i, j, gpu_out[i * L + j], cpu_out[i * L + j], RESET);
                exit(EXIT_FAILURE);
            }
        }
    }
    printf("%sVerification passed! GPU results match CPU baseline.%s\n", DGREEN, RESET);
    return 0;
}

// Verify GPU output against CPU baseline
inline void verify(int *gpu_out, T* rea, T* ref, unsigned int L) {
    // Allocate and initialize CPU output matrix
    int* cpu_out = (int*)malloc(L * L * sizeof(int));
    memset(cpu_out, 0, L * L * sizeof(int));
    
    // Compute CPU baseline
    run_sw_cpu(cpu_out, rea, ref, L);
    
    // Compare outputs
    compare_output(gpu_out, cpu_out, L);
    
    // Free CPU output
    free(cpu_out);
}

#endif
