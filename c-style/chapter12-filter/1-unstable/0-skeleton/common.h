
__host__ __device__ inline bool cond(unsigned int val) {
    return val < 768;
}

unsigned int filter_gpu(unsigned int* input, unsigned int* output, unsigned int N);

