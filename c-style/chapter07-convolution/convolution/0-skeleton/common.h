
#define FILTER_RADIUS 2
#define FILTER_DIM ((FILTER_RADIUS)*2 + 1)

void convolution_gpu(float filter[][FILTER_DIM], float* input, float* output, unsigned int width, unsigned int height);

