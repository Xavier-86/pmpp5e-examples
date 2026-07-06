
#include "common.h"
#include "timer.h"

#include <cuda/std/limits>

#define UNVISITED cuda::std::numeric_limits<unsigned int>::max()

__global__ void bfs_kernel(COOGraph cooGraph, unsigned int* level, unsigned int* newVertexVisited, unsigned int currLevel) {
    unsigned int edge = blockIdx.x*blockDim.x + threadIdx.x;
    if(edge < cooGraph.numEdges) {
        unsigned int vertex = cooGraph.src[edge];
        unsigned int neighbor = cooGraph.dst[edge];
        if(level[vertex] == currLevel - 1) {
            if(level[neighbor] == UNVISITED) {
                level[neighbor] = currLevel;
                *newVertexVisited = 1;
            }
        }
    }
}

void bfs_gpu(COOGraph cooGraph, unsigned int srcVertex, unsigned int* level) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    COOGraph cooGraph_d;
    cooGraph_d.numVertices = cooGraph.numVertices;
    cooGraph_d.numEdges = cooGraph.numEdges;
    cudaMalloc((void**) &cooGraph_d.src, cooGraph_d.numEdges*sizeof(unsigned int));
    cudaMalloc((void**) &cooGraph_d.dst, cooGraph_d.numEdges*sizeof(unsigned int));
    unsigned int* level_d;
    cudaMalloc((void**) &level_d, cooGraph_d.numVertices*sizeof(unsigned int));
    unsigned int* newVertexVisited_d;
    cudaMalloc((void**) &newVertexVisited_d, sizeof(unsigned int));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(cooGraph_d.src, cooGraph.src, cooGraph_d.numEdges*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(cooGraph_d.dst, cooGraph.dst, cooGraph_d.numEdges*sizeof(unsigned int), cudaMemcpyHostToDevice);
    level[srcVertex] = 0;
    cudaMemcpy(level_d, level, cooGraph_d.numVertices*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    unsigned int numThreadsPerBlock = 256;
    unsigned int numBlocks = (cooGraph_d.numEdges + numThreadsPerBlock - 1)/numThreadsPerBlock;
    unsigned int newVertexVisited = 1;
    for(unsigned int currLevel = 1; newVertexVisited; ++currLevel) { 
        newVertexVisited = 0;
        cudaMemcpy(newVertexVisited_d, &newVertexVisited, sizeof(unsigned int), cudaMemcpyHostToDevice);
        bfs_kernel <<< numBlocks, numThreadsPerBlock >>> (cooGraph_d, level_d, newVertexVisited_d, currLevel);
        cudaMemcpy(&newVertexVisited, newVertexVisited_d, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(level, level_d, cooGraph_d.numVertices*sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(cooGraph_d.src);
    cudaFree(cooGraph_d.dst);
    cudaFree(level_d);
    cudaFree(newVertexVisited_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

