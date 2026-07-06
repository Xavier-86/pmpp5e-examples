
#include "common.h"
#include "timer.h"

void spmv_csr_cpu(CSRMatrix csrMatrix, float* inVector, float* outVector) {
    for(unsigned int row = 0; row < csrMatrix.numRows; ++row) {
        float sum = 0.0f;
        for(unsigned int i = csrMatrix.rowPtrs[row]; i < csrMatrix.rowPtrs[row + 1]; ++i) {
            unsigned int col = csrMatrix.colIdxs[i];
            float value = csrMatrix.values[i];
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

struct CSRMatrix coo2csr(struct COOMatrix cooMatrix) {

    struct CSRMatrix csrMatrix;

    // Initialize fields
    csrMatrix.numRows = cooMatrix.numRows;
    csrMatrix.numCols = cooMatrix.numCols;
    csrMatrix.numNonzeros = cooMatrix.numNonzeros;
    csrMatrix.rowPtrs = (unsigned int*) malloc((csrMatrix.numRows + 1)*sizeof(unsigned int));
    csrMatrix.colIdxs = (unsigned int*) malloc(csrMatrix.numNonzeros*sizeof(unsigned int));
    csrMatrix.values = (float*) malloc(csrMatrix.numNonzeros*sizeof(float));

    // Histogram rowIdxs
    memset(csrMatrix.rowPtrs, 0, (csrMatrix.numRows + 1)*sizeof(unsigned int));
    for(unsigned int i = 0; i < cooMatrix.numNonzeros; ++i) {
        unsigned int rowIdx = cooMatrix.rowIdxs[i];
        csrMatrix.rowPtrs[rowIdx]++;
    }

    // Prefix sum rowPtrs
    unsigned int sumBeforeNextRow = 0;
    for(unsigned int rowIdx = 0; rowIdx < csrMatrix.numRows; ++rowIdx) {
        unsigned int sumBeforeRow = sumBeforeNextRow;
        sumBeforeNextRow += csrMatrix.rowPtrs[rowIdx];
        csrMatrix.rowPtrs[rowIdx] = sumBeforeRow;
    }
    csrMatrix.rowPtrs[csrMatrix.numRows] = sumBeforeNextRow;

    // Bin the nonzeros
    for(unsigned int i = 0; i < cooMatrix.numNonzeros; ++i) {
        unsigned int rowIdx = cooMatrix.rowIdxs[i];
        unsigned int nnzIdx = csrMatrix.rowPtrs[rowIdx]++;
        csrMatrix.colIdxs[nnzIdx] = cooMatrix.colIdxs[i];
        csrMatrix.values[nnzIdx] = cooMatrix.values[i];
    }

    // Restore rowPtrs
    for(unsigned int rowIdx = csrMatrix.numRows - 1; rowIdx > 0; --rowIdx) {
        csrMatrix.rowPtrs[rowIdx] = csrMatrix.rowPtrs[rowIdx - 1];
    }
    csrMatrix.rowPtrs[0] = 0;

    return csrMatrix;

}

void freeCSRMatrix(struct CSRMatrix csrMatrix) {
    free(csrMatrix.rowPtrs);
    free(csrMatrix.colIdxs);
    free(csrMatrix.values);
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    const char* fileName = (argc > 1)?argv[1]:"data/bcsstk30.mtx";
    COOMatrix cooMatrix = readCOOMatrix(fileName);
    CSRMatrix csrMatrix = coo2csr(cooMatrix);
    float* inVector = (float*) malloc(csrMatrix.numCols*sizeof(float));
    float* outVector_cpu = (float*) malloc(csrMatrix.numRows*sizeof(float));
    float* outVector_gpu = (float*) malloc(csrMatrix.numRows*sizeof(float));
    for(unsigned int i = 0; i < csrMatrix.numCols; ++i) {
        inVector[i] = 1.0f;
    }

    // Compute on CPU
    startTime(&timer);
    spmv_csr_cpu(csrMatrix, inVector, outVector_cpu);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    spmv_csr_gpu(csrMatrix, inVector, outVector_gpu);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int i = 0; i < csrMatrix.numRows; ++i) {
        float diff = (outVector_cpu[i] - outVector_gpu[i])/outVector_cpu[i];
        const float tolerance = 0.00001;
        if(diff > tolerance || diff < -tolerance) {
            printf("Mismatch detected at index %u (CPU result = %e, GPU result = %e)\n", i, outVector_cpu[i], outVector_gpu[i]);
            exit(0);
        }
    }

    // Free memory
    freeCOOMatrix(cooMatrix);
    freeCSRMatrix(csrMatrix);
    free(inVector);
    free(outVector_cpu);
    free(outVector_gpu);

    return 0;

}

