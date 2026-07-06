#ifndef _VERIFY_H_
#define _VERIFY_H_

#include "common.h"
#include "timer.h"
#include <math.h>

inline int verify(int *h_dist1, int* h_dist2, int num_of_nodes) {
    for(int i = 0; i < num_of_nodes; i++) {
        for(int j = 0; j < num_of_nodes; j++) {
            if(h_dist1[i * num_of_nodes + j] != h_dist2[i * num_of_nodes + j]){
                printf("%sDistance table element %d does not match the expected value%s\n", RED, i * num_of_nodes + j, RESET);
                exit(EXIT_FAILURE);
            }
        }
    }
    printf("%sVerification passed! GPU results match CPU baseline.%s\n", DGREEN, RESET);
    return 0;
}

#endif
