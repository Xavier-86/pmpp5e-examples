
#include "common.h"
#include "timer.h"

void convolution_cpu(float filter[][FILTER_DIM], float* input, float* output, unsigned int width, unsigned int height) {
    for (int outRow = 0; outRow < height; ++outRow) {
        for (int outCol = 0; outCol < width; ++outCol) {
            float sum = 0.0f;
            for(int filterRow = 0; filterRow < FILTER_DIM; ++filterRow) {
                for(int filterCol = 0; filterCol < FILTER_DIM; ++filterCol) {
                    int inRow = outRow - FILTER_RADIUS + filterRow;
                    int inCol = outCol - FILTER_RADIUS + filterCol;
                    if(inRow >= 0 && inRow < height && inCol >= 0 && inCol < width) {
                        sum += filter[filterRow][filterCol]*input[inRow*width + inCol];
                    }
                }
            }
            output[outRow*width + outCol] = sum;
        }
    }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    float filter[FILTER_DIM][FILTER_DIM];
    unsigned int height = (argc > 1)?(atoi(argv[1])):4096;
    unsigned int width = (argc > 2)?(atoi(argv[2])):4096;
    float* input = (float*) malloc(width*height*sizeof(float));
    float* output_cpu = (float*) malloc(width*height*sizeof(float));
    float* output_gpu = (float*) malloc(width*height*sizeof(float));
    for (unsigned int filterRow = 0; filterRow < FILTER_DIM; ++filterRow) {
        for (unsigned int filterCol = 0; filterCol < FILTER_DIM; ++filterCol) {
            filter[filterRow][filterCol] = rand()*100.0/RAND_MAX;
        }
    }
    for (unsigned int row = 0; row < height; ++row) {
        for (unsigned int col = 0; col < width; ++col) {
            input[row*width + col] = rand()*100.0/RAND_MAX;
        }
    }

    // Compute on CPU
    startTime(&timer);
    convolution_cpu(filter, input, output_cpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    convolution_gpu(filter, input, output_gpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for (unsigned int row = 0; row < height; ++row) {
        for (unsigned int col = 0; col < width; ++col) {
            float diff = (output_cpu[row*width + col] - output_gpu[row*width + col])/output_cpu[row*width + col];
            const float tolerance = 0.00001;
            if(diff > tolerance || diff < -tolerance) {
                printf("Mismatch at row %u, col %u (CPU result = %e, GPU result = %e)\n", row, col, output_cpu[row*width + col], output_gpu[row*width + col]);
                exit(0);
            }
        }
    }

    // Free memory
    free(input);
    free(output_cpu);
    free(output_gpu);

    return 0;

}

