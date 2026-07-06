
#include "common.h"
#include "timer.h"

#include <cuda/std/limits>

#define UNVISITED cuda::std::numeric_limits<unsigned int>::max()

__global__ void bfs_kernel(CSCGraph cscGraph, unsigned int* level, unsigned int* newVertexVisited, unsigned int currLevel) {
    unsigned int vertex = blockIdx.x*blockDim.x + threadIdx.x;
    if(vertex < cscGraph.numVertices) {
        if(level[vertex] == UNVISITED) {
            for(unsigned int edge = cscGraph.dstPtrs[vertex]; edge < cscGraph.dstPtrs[vertex + 1]; ++edge) {
                unsigned int neighbor = cscGraph.src[edge];
                if(level[neighbor] == currLevel - 1) {
                    level[vertex] = currLevel;
                    *newVertexVisited = 1;
                    break;
                }
            }
        }
    }
}

void bfs_gpu(CSCGraph cscGraph, unsigned int srcVertex, unsigned int* level) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    CSCGraph cscGraph_d;
    cscGraph_d.numVertices = cscGraph.numVertices;
    cscGraph_d.numEdges = cscGraph.numEdges;
    cudaMalloc((void**) &cscGraph_d.dstPtrs, (cscGraph_d.numVertices + 1)*sizeof(unsigned int));
    cudaMalloc((void**) &cscGraph_d.src, cscGraph_d.numEdges*sizeof(unsigned int));
    unsigned int* level_d;
    cudaMalloc((void**) &level_d, cscGraph_d.numVertices*sizeof(unsigned int));
    unsigned int* newVertexVisited_d;
    cudaMalloc((void**) &newVertexVisited_d, sizeof(unsigned int));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(cscGraph_d.dstPtrs, cscGraph.dstPtrs, (cscGraph_d.numVertices + 1)*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(cscGraph_d.src, cscGraph.src, cscGraph_d.numEdges*sizeof(unsigned int), cudaMemcpyHostToDevice);
    level[srcVertex] = 0;
    cudaMemcpy(level_d, level, cscGraph_d.numVertices*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    unsigned int numThreadsPerBlock = 256;
    unsigned int numBlocks = (cscGraph_d.numVertices + numThreadsPerBlock - 1)/numThreadsPerBlock;
    unsigned int newVertexVisited = 1;
    for(unsigned int currLevel = 1; newVertexVisited; ++currLevel) { 
        newVertexVisited = 0;
        cudaMemcpy(newVertexVisited_d, &newVertexVisited, sizeof(unsigned int), cudaMemcpyHostToDevice);
        bfs_kernel <<< numBlocks, numThreadsPerBlock >>> (cscGraph_d, level_d, newVertexVisited_d, currLevel);
        cudaMemcpy(&newVertexVisited, newVertexVisited_d, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(level, level_d, cscGraph_d.numVertices*sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(cscGraph_d.dstPtrs);
    cudaFree(cscGraph_d.src);
    cudaFree(level_d);
    cudaFree(newVertexVisited_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

