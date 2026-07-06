
#include "common.h"
#include "timer.h"

void spmv_ell_cpu(ELLMatrix ellMatrix, float* inVector, float* outVector) {
    for(unsigned int row = 0; row < ellMatrix.numRows; ++row) {
        float sum = 0.0f;
        for(unsigned int nnzIdx = 0; nnzIdx < ellMatrix.nnzPerRow[row]; ++nnzIdx) {
            unsigned int i = nnzIdx*ellMatrix.numRows + row;
            unsigned int col = ellMatrix.colIdxs[i];
            float value = ellMatrix.values[i];
            sum += inVector[col]*value;
        }
        outVector[row] = sum;
    }
}

struct COOMatrix {
    unsigned int numRows;
    unsigned int numCols;
    unsigned int numNonzeros;
    unsigned int* rowIdxs;
    unsigned int* colIdxs;
    float* values;
};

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

struct ELLMatrix coo2ell(struct COOMatrix cooMatrix) {

    struct ELLMatrix ellMatrix;

    // Initialize fields
    ellMatrix.numRows = cooMatrix.numRows;
    ellMatrix.numCols = cooMatrix.numCols;
    ellMatrix.nnzPerRow = (unsigned int*) malloc(ellMatrix.numRows*sizeof(unsigned int));

    // Histogram rowIdxs
    ellMatrix.maxNNZPerRow = 0;
    memset(ellMatrix.nnzPerRow, 0, ellMatrix.numRows*sizeof(unsigned int));
    for(unsigned int i = 0; i < cooMatrix.numNonzeros; ++i) {
        unsigned int rowIdx = cooMatrix.rowIdxs[i];
        ellMatrix.nnzPerRow[rowIdx]++;
        if(ellMatrix.nnzPerRow[rowIdx] > ellMatrix.maxNNZPerRow) {
            ellMatrix.maxNNZPerRow = ellMatrix.nnzPerRow[rowIdx];
        }
    }

    // Allocate data
    ellMatrix.colIdxs = (unsigned int*) malloc(ellMatrix.numRows*ellMatrix.maxNNZPerRow*sizeof(unsigned int));
    ellMatrix.values = (float*) malloc(ellMatrix.numRows*ellMatrix.maxNNZPerRow*sizeof(float));

    // Bin the nonzeros
    unsigned int* nnzIdxPerRow = (unsigned int*) malloc(ellMatrix.numRows*sizeof(unsigned int));
    memset(nnzIdxPerRow, 0, ellMatrix.numRows*sizeof(unsigned int));
    for(unsigned int i = 0; i < cooMatrix.numNonzeros; ++i) {
        unsigned int rowIdx = cooMatrix.rowIdxs[i];
        unsigned int nnzIdx = nnzIdxPerRow[rowIdx]*ellMatrix.numRows + rowIdx;
        nnzIdxPerRow[rowIdx]++;
        ellMatrix.colIdxs[nnzIdx] = cooMatrix.colIdxs[i];
        ellMatrix.values[nnzIdx] = cooMatrix.values[i];
    }
    free(nnzIdxPerRow);

    return ellMatrix;

}

void freeELLMatrix(struct ELLMatrix ellMatrix) {
    free(ellMatrix.nnzPerRow);
    free(ellMatrix.colIdxs);
    free(ellMatrix.values);
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    const char* fileName = (argc > 1)?argv[1]:"data/bcsstk30.mtx";
    COOMatrix cooMatrix = readCOOMatrix(fileName);
    ELLMatrix ellMatrix = coo2ell(cooMatrix);
    float* inVector = (float*) malloc(ellMatrix.numCols*sizeof(float));
    float* outVector_cpu = (float*) malloc(ellMatrix.numRows*sizeof(float));
    float* outVector_gpu = (float*) malloc(ellMatrix.numRows*sizeof(float));
    for(unsigned int i = 0; i < ellMatrix.numCols; ++i) {
        inVector[i] = 1.0f;
    }

    // Compute on CPU
    startTime(&timer);
    spmv_ell_cpu(ellMatrix, inVector, outVector_cpu);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    spmv_ell_gpu(ellMatrix, inVector, outVector_gpu);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int i = 0; i < ellMatrix.numRows; ++i) {
        float diff = (outVector_cpu[i] - outVector_gpu[i])/outVector_cpu[i];
        const float tolerance = 0.00001;
        if(diff > tolerance || diff < -tolerance) {
            printf("Mismatch detected at index %u (CPU result = %e, GPU result = %e)\n", i, outVector_cpu[i], outVector_gpu[i]);
            exit(0);
        }
    }

    // Free memory
    freeCOOMatrix(cooMatrix);
    freeELLMatrix(ellMatrix);
    free(inVector);
    free(outVector_cpu);
    free(outVector_gpu);

    return 0;

}

