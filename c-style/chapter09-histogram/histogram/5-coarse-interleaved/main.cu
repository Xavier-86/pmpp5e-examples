
#include "common.h"
#include "timer.h"

void histogram_cpu(unsigned char* image, unsigned int* bins, unsigned int width, unsigned int height) {
    for(unsigned int i = 0; i < width*height; ++i) {
        unsigned char b = image[i];
        ++bins[b];
    }
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    unsigned int height = (argc > 1)?(atoi(argv[1])):4096;
    unsigned int width = (argc > 2)?(atoi(argv[2])):4096;
    unsigned char* image = (unsigned char*) malloc(width*height*sizeof(unsigned char));
    unsigned int* bins_cpu = (unsigned int*) malloc(NUM_BINS*sizeof(unsigned int));
    unsigned int* bins_gpu = (unsigned int*) malloc(NUM_BINS*sizeof(unsigned int));
    for (unsigned int row = 0; row < height; ++row) {
        for (unsigned int col = 0; col < width; ++col) {
            image[row*width + col] = rand()%256;
        }
    }
    memset(bins_cpu, 0, NUM_BINS*sizeof(unsigned int));

    // Compute on CPU
    startTime(&timer);
    histogram_cpu(image, bins_cpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    histogram_gpu(image, bins_gpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for (unsigned int b = 0; b < NUM_BINS; ++b) {
        if(bins_cpu[b] != bins_gpu[b]) {
            printf("Mismatch at bin %u (CPU result = %u, GPU result = %u)\n", b, bins_cpu[b], bins_gpu[b]);
            exit(0);
        }
    }

    // Free memory
    free(image);
    free(bins_cpu);
    free(bins_gpu);

    return 0;

}

