
#include "common.h"
#include "timer.h"

void potential_cpu(float* Q, float* X, float* Y, float* Z, unsigned int numAtoms, float* V, unsigned int numPoints) {
    for(unsigned int atom = 0; atom < numAtoms; ++atom) {
        float q = Q[atom];
        float x = X[atom];
        float y = Y[atom];
        float z = Z[atom];
        for(unsigned int i = 0; i < numPoints; ++i) {
            float dz = z - i;
            float dz2 = dz*dz;
            for(unsigned int j = 0; j < numPoints; ++j) {
                float dy = y - j;
                float dy2 = dy*dy;
                float dy2dz2 = dz2 + dy2;
                for(unsigned int k = 0; k < numPoints; ++k) {
                    float dx = x - k;
                    V[i*numPoints*numPoints + j*numPoints + k] += q/sqrtf(dx*dx + dy2dz2);
                }
            }
        }
    }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int numPoints = (argc > 1)?(atoi(argv[1])):32;
    unsigned int numAtoms = (argc > 2)?(atoi(argv[2])):(1 << 15);
    float* Q = (float*) malloc(numAtoms*sizeof(float));
    float* X = (float*) malloc(numAtoms*sizeof(float));
    float* Y = (float*) malloc(numAtoms*sizeof(float));
    float* Z = (float*) malloc(numAtoms*sizeof(float));
    float* V_cpu = (float*) malloc(numPoints*numPoints*numPoints*sizeof(float));
    float* V_gpu = (float*) malloc(numPoints*numPoints*numPoints*sizeof(float));
    for(unsigned int atom = 0; atom < numAtoms; ++atom) {
        Q[atom] = 1.0f + rand()*100.0/RAND_MAX;
        X[atom] = rand()*1.0*numPoints/RAND_MAX;
        Y[atom] = rand()*1.0*numPoints/RAND_MAX;
        Z[atom] = rand()*1.0*numPoints/RAND_MAX;
    }
    memset(V_cpu, 0, numPoints*numPoints*numPoints*sizeof(float));

    // Compute on CPU
    startTime(&timer);
    potential_cpu(Q, X, Y, Z, numAtoms, V_cpu, numPoints);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    potential_gpu(Q, X, Y, Z, numAtoms, V_gpu, numPoints);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for (unsigned int i = 0; i < numPoints; ++i) {
        for (unsigned int j = 0; j < numPoints; ++j) {
            for (unsigned int k = 0; k < numPoints; ++k) {
                float diff = (V_cpu[i*numPoints*numPoints + j*numPoints + k] - V_gpu[i*numPoints*numPoints + j*numPoints + k])/V_cpu[i*numPoints*numPoints + j*numPoints + k];
                const float tolerance = 0.0001;
                if(diff > tolerance || diff < -tolerance) {
                    printf("Mismatch at i = %u, j = %u, k = %u (CPU result = %e, GPU result = %e)\n", i, j, k, V_cpu[i*numPoints*numPoints + j*numPoints + k], V_gpu[i*numPoints*numPoints + j*numPoints + k]);
                    exit(0);
                }
            }
        }
    }

    // Free memory
    free(Q);
    free(X);
    free(Y);
    free(Z);
    free(V_cpu);
    free(V_gpu);

    return 0;

}

