
struct CSRMatrix {
    unsigned int numRows;
    unsigned int numCols;
    unsigned int numNonzeros;
    unsigned int* rowPtrs;
    unsigned int* colIdxs;
    float* values;
};

void spmv_csr_gpu(CSRMatrix csrMatrix, float* inVector, float* outVector);

