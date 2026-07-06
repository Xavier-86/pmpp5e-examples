
#include "common.h"
#include "timer.h"

void spmv_csc_cpu(CSCMatrix cscMatrix, float* inVector, float* outVector) {
    for(unsigned int col = 0; col < cscMatrix.numCols; ++col) {
        float inValue = inVector[col];
        for(unsigned int i = cscMatrix.colPtrs[col]; i < cscMatrix.colPtrs[col + 1]; ++i) {
            unsigned int row = cscMatrix.rowIdxs[i];
            float value = cscMatrix.values[i];
            outVector[row] += inValue*value;
        }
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

struct CSCMatrix coo2csc(struct COOMatrix cooMatrix) {

    struct CSCMatrix cscMatrix;

    // Initialize fields
    cscMatrix.numRows = cooMatrix.numRows;
    cscMatrix.numCols = cooMatrix.numCols;
    cscMatrix.numNonzeros = cooMatrix.numNonzeros;
    cscMatrix.colPtrs = (unsigned int*) malloc((cscMatrix.numCols + 1)*sizeof(unsigned int));
    cscMatrix.rowIdxs = (unsigned int*) malloc(cscMatrix.numNonzeros*sizeof(unsigned int));
    cscMatrix.values = (float*) malloc(cscMatrix.numNonzeros*sizeof(float));

    // Histogram colIdxs
    memset(cscMatrix.colPtrs, 0, (cscMatrix.numCols + 1)*sizeof(unsigned int));
    for(unsigned int i = 0; i < cooMatrix.numNonzeros; ++i) {
        unsigned int colIdx = cooMatrix.colIdxs[i];
        cscMatrix.colPtrs[colIdx]++;
    }

    // Prefix sum colPtrs
    unsigned int sumBeforeNextCol = 0;
    for(unsigned int colIdx = 0; colIdx < cscMatrix.numCols; ++colIdx) {
        unsigned int sumBeforeCol = sumBeforeNextCol;
        sumBeforeNextCol += cscMatrix.colPtrs[colIdx];
        cscMatrix.colPtrs[colIdx] = sumBeforeCol;
    }
    cscMatrix.colPtrs[cscMatrix.numCols] = sumBeforeNextCol;

    // Bin the nonzeros
    for(unsigned int i = 0; i < cooMatrix.numNonzeros; ++i) {
        unsigned int colIdx = cooMatrix.colIdxs[i];
        unsigned int nnzIdx = cscMatrix.colPtrs[colIdx]++;
        cscMatrix.rowIdxs[nnzIdx] = cooMatrix.rowIdxs[i];
        cscMatrix.values[nnzIdx] = cooMatrix.values[i];
    }

    // Restore colPtrs
    for(unsigned int colIdx = cscMatrix.numCols - 1; colIdx > 0; --colIdx) {
        cscMatrix.colPtrs[colIdx] = cscMatrix.colPtrs[colIdx - 1];
    }
    cscMatrix.colPtrs[0] = 0;

    return cscMatrix;

}

void freeCSCMatrix(struct CSCMatrix cscMatrix) {
    free(cscMatrix.colPtrs);
    free(cscMatrix.rowIdxs);
    free(cscMatrix.values);
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    const char* fileName = (argc > 1)?argv[1]:"data/bcsstk30.mtx";
    COOMatrix cooMatrix = readCOOMatrix(fileName);
    CSCMatrix cscMatrix = coo2csc(cooMatrix);
    float* inVector = (float*) malloc(cscMatrix.numCols*sizeof(float));
    float* outVector_cpu = (float*) malloc(cscMatrix.numRows*sizeof(float));
    float* outVector_gpu = (float*) malloc(cscMatrix.numRows*sizeof(float));
    for(unsigned int i = 0; i < cscMatrix.numCols; ++i) {
        inVector[i] = 1.0f;
    }
    memset(outVector_cpu, 0, cscMatrix.numRows*sizeof(float));

    // Compute on CPU
    startTime(&timer);
    spmv_csc_cpu(cscMatrix, inVector, outVector_cpu);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    spmv_csc_gpu(cscMatrix, inVector, outVector_gpu);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int i = 0; i < cscMatrix.numRows; ++i) {
        float diff = (outVector_cpu[i] - outVector_gpu[i])/outVector_cpu[i];
        const float tolerance = 0.00001;
        if(diff > tolerance || diff < -tolerance) {
            printf("Mismatch detected at index %u (CPU result = %e, GPU result = %e)\n", i, outVector_cpu[i], outVector_gpu[i]);
            exit(0);
        }
    }

    // Free memory
    freeCOOMatrix(cooMatrix);
    freeCSCMatrix(cscMatrix);
    free(inVector);
    free(outVector_cpu);
    free(outVector_gpu);

    return 0;

}

