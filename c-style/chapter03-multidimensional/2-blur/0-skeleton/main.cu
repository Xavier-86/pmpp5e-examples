
#include "common.h"
#include "timer.h"

void blur_cpu(unsigned char* image, unsigned char* blurred, unsigned int width, unsigned int height) {
    for (int outRow = 0; outRow < height; ++outRow) {
        for (int outCol = 0; outCol < width; ++outCol) {
            unsigned int average = 0;
            for(int inRow = outRow - BLUR_SIZE; inRow < outRow + BLUR_SIZE + 1; ++inRow) {
                for(int inCol = outCol - BLUR_SIZE; inCol < outCol + BLUR_SIZE + 1; ++inCol) {
                    if(inRow >= 0 && inRow < height && inCol >= 0 && inCol < width) {
                        average += image[inRow*width + inCol];
                    }
                }
            }
            blurred[outRow*width + outCol] = (unsigned char)(average/((2*BLUR_SIZE + 1)*(2*BLUR_SIZE + 1)));
        }
    }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int height = (argc > 1)?(atoi(argv[1])):512;
    unsigned int width = (argc > 2)?(atoi(argv[2])):1024;
    unsigned char* image = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    unsigned char* blurred_cpu = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    unsigned char* blurred_gpu = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    for (unsigned int row = 0; row < height; ++row) {
        for (unsigned int col = 0; col < width; ++col) {
            image[row*width + col] = rand();
        }
    }

    // Compute on CPU
    startTime(&timer);
    blur_cpu(image, blurred_cpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    blur_gpu(image, blurred_gpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for (unsigned int row = 0; row < height; ++row) {
        for (unsigned int col = 0; col < width; ++col) {
            if(blurred_cpu[row*width + col] != blurred_gpu[row*width + col]) {
                printf("Mismatch at row %u, col %u (CPU result = %u, GPU result = %u)\n", row, col, blurred_cpu[row*width + col], blurred_gpu[row*width + col]);
                exit(0);
            }
        }
    }

    // Free memory
    free(image);
    free(blurred_cpu);
    free(blurred_gpu);

    return 0;

}

