
struct CSCMatrix {
    unsigned int numRows;
    unsigned int numCols;
    unsigned int numNonzeros;
    unsigned int* colPtrs;
    unsigned int* rowIdxs;
    float* values;
};

void spmv_csc_gpu(CSCMatrix cscMatrix, float* inVector, float* outVector);

