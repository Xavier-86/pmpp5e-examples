
struct ELLMatrix {
    unsigned int numRows;
    unsigned int numCols;
    unsigned int maxNNZPerRow;
    unsigned int* nnzPerRow;
    unsigned int* colIdxs;
    float* values;
};

void spmv_ell_gpu(ELLMatrix ellMatrix, float* inVector, float* outVector);

