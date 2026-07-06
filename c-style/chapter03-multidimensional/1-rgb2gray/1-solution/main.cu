
#include "common.h"
#include "timer.h"

void rgb2gray_cpu(unsigned char* red, unsigned char* green, unsigned char* blue, unsigned char* gray, unsigned int width, unsigned int height) {
    for (unsigned int row = 0; row < height; ++row) {
        for (unsigned int col = 0; col < width; ++col) {
            gray[row*width + col] = red[row*width + col]*3/10 + green[row*width + col]*6/10 + blue[row*width + col]/10;
        }
    }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int height = (argc > 1)?(atoi(argv[1])):512;
    unsigned int width = (argc > 2)?(atoi(argv[2])):1024;
    unsigned char* red = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    unsigned char* green = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    unsigned char* blue = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    unsigned char* gray_cpu = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    unsigned char* gray_gpu = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    for (unsigned int row = 0; row < height; ++row) {
        for (unsigned int col = 0; col < width; ++col) {
            red[row*width + col] = rand();
            green[row*width + col] = rand();
            blue[row*width + col] = rand();
        }
    }

    // Compute on CPU
    startTime(&timer);
    rgb2gray_cpu(red, green, blue, gray_cpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    rgb2gray_gpu(red, green, blue, gray_gpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for (unsigned int row = 0; row < height; ++row) {
        for (unsigned int col = 0; col < width; ++col) {
            if(gray_cpu[row*width + col] != gray_gpu[row*width + col]) {
                printf("Mismatch at row %u, col %u (CPU result = %u, GPU result = %u)\n", row, col, gray_cpu[row*width + col], gray_gpu[row*width + col]);
                exit(0);
            }
        }
    }

    // Free memory
    free(red);
    free(green);
    free(blue);
    free(gray_cpu);
    free(gray_gpu);

    return 0;

}

