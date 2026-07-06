
#include "common.h"
#include "timer.h"

void spmv_coo_cpu(COOMatrix cooMatrix, float* inVector, float* outVector) {
    for(unsigned int i = 0; i < cooMatrix.numNonzeros; ++i) {
        unsigned int row = cooMatrix.rowIdxs[i];
        unsigned int col = cooMatrix.colIdxs[i];
        float value = cooMatrix.values[i];
        outVector[row] += inVector[col]*value;
    }
}

struct COOMatrix readCOOMatrix(const char* fileName) {

    struct COOMatrix cooMatrix;

    // Initialize fields
    FILE* fp = fopen(fileName, "r");
    int x = 1;
    x |= fscanf(fp, "%u", &cooMatrix.numRows);
    x |= fscanf(fp, "%u", &cooMatrix.numCols);
    x |= fscanf(fp, "%u", &cooMatrix.numNonzeros);
    cooMatrix.rowIdxs = (unsigned int*) malloc(cooMatrix.numNonzeros*sizeof(unsigned int));
    cooMatrix.colIdxs = (unsigned int*) malloc(cooMatrix.numNonzeros*sizeof(unsigned int));
    cooMatrix.values = (float*) malloc(cooMatrix.numNonzeros*sizeof(float));

    // Read the nonzeros
    for(unsigned int i = 0; i < cooMatrix.numNonzeros; ++i) {
        unsigned int rowIdx;
        x |= fscanf(fp, "%u", &rowIdx);
        cooMatrix.rowIdxs[i] = rowIdx - 1; // File format indexes begin at 1
        unsigned int colIdx;
        x |= fscanf(fp, "%u", &colIdx);
        cooMatrix.colIdxs[i] = colIdx - 1; // File format indexes begin at 1
        cooMatrix.values[i] = 1.0f;
    }

    return cooMatrix;

}

void freeCOOMatrix(struct COOMatrix cooMatrix) {
    free(cooMatrix.rowIdxs);
    free(cooMatrix.colIdxs);
    free(cooMatrix.values);
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    const char* fileName = (argc > 1)?argv[1]:"data/bcsstk30.mtx";
    COOMatrix cooMatrix = readCOOMatrix(fileName);
    float* inVector = (float*) malloc(cooMatrix.numCols*sizeof(float));
    float* outVector_cpu = (float*) malloc(cooMatrix.numRows*sizeof(float));
    float* outVector_gpu = (float*) malloc(cooMatrix.numRows*sizeof(float));
    for(unsigned int i = 0; i < cooMatrix.numCols; ++i) {
        inVector[i] = 1.0f;
    }
    memset(outVector_cpu, 0, cooMatrix.numRows*sizeof(float));

    // Compute on CPU
    startTime(&timer);
    spmv_coo_cpu(cooMatrix, inVector, outVector_cpu);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    spmv_coo_gpu(cooMatrix, inVector, outVector_gpu);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int i = 0; i < cooMatrix.numRows; ++i) {
        float diff = (outVector_cpu[i] - outVector_gpu[i])/outVector_cpu[i];
        const float tolerance = 0.00001;
        if(diff > tolerance || diff < -tolerance) {
            printf("Mismatch detected at index %u (CPU result = %e, GPU result = %e)\n", i, outVector_cpu[i], outVector_gpu[i]);
            exit(0);
        }
    }

    // Free memory
    freeCOOMatrix(cooMatrix);
    free(inVector);
    free(outVector_cpu);
    free(outVector_gpu);

    return 0;

}

