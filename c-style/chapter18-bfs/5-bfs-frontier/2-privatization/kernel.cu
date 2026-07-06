
#include "common.h"
#include "timer.h"

#define LOCAL_FRONTIER_CAPACITY 1500

#include <cuda/std/limits>

#define UNVISITED cuda::std::numeric_limits<unsigned int>::max()

#include <cuda/atomic>

__device__ inline unsigned int visitVertexAtomically(unsigned int vertex, unsigned int*level, unsigned int currLevel) {
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> level_ref(level[vertex]);
    unsigned int unvisited = UNVISITED;
    unsigned int visitSuccess = level_ref.compare_exchange_strong(unvisited, currLevel, cuda::memory_order_relaxed, cuda::memory_order_relaxed);
    return visitSuccess;
}

__global__ void bfs_kernel(CSRGraph csrGraph, unsigned int* level, unsigned int* prevFrontier, unsigned int* currFrontier, unsigned int numPrevFrontier, unsigned int* numCurrFrontier,  unsigned int currLevel) {

    // Initialize privatized frontier
    __shared__ unsigned int currFrontier_s[LOCAL_FRONTIER_CAPACITY];
    __shared__ unsigned int numCurrFrontier_s;
    if(threadIdx.x == 0) {
        numCurrFrontier_s = 0;
    }
    __syncthreads();

    // Perform BFS
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i < numPrevFrontier) {
        unsigned int vertex = prevFrontier[i];
        for(unsigned int edge = csrGraph.srcPtrs[vertex]; edge < csrGraph.srcPtrs[vertex + 1]; ++edge) {
            unsigned int neighbor = csrGraph.dst[edge];
            if(visitVertexAtomically(neighbor, level, currLevel)) {
                cuda::atomic_ref<unsigned int, cuda::thread_scope_block> numCurrFrontier_s_ref(numCurrFrontier_s);
                unsigned int currFrontierIdx_s = numCurrFrontier_s_ref.fetch_add(1, cuda::memory_order_relaxed);
                if(currFrontierIdx_s < LOCAL_FRONTIER_CAPACITY) {
                    currFrontier_s[currFrontierIdx_s] = neighbor;
                } else {
                    numCurrFrontier_s = LOCAL_FRONTIER_CAPACITY;
                    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> numCurrFrontier_ref(*numCurrFrontier);
                    unsigned int currFrontierIdx = numCurrFrontier_ref.fetch_add(1, cuda::memory_order_relaxed);
                    currFrontier[currFrontierIdx] = neighbor;
                }
            }
        }
    }
    __syncthreads();

    // Allocate in global frontier
    __shared__ unsigned int currFrontierStartIdx;
    if(threadIdx.x == 0) {
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> numCurrFrontier_ref(*numCurrFrontier);
        currFrontierStartIdx = numCurrFrontier_ref.fetch_add(numCurrFrontier_s, cuda::memory_order_relaxed);
    }
    __syncthreads();

    // Commit to global frontier
    for(unsigned int currFrontierIdx_s = threadIdx.x; currFrontierIdx_s < numCurrFrontier_s; currFrontierIdx_s += blockDim.x) {
        unsigned int currFrontierIdx = currFrontierStartIdx + currFrontierIdx_s;
        currFrontier[currFrontierIdx] = currFrontier_s[currFrontierIdx_s];
    }

}

void bfs_gpu(CSRGraph csrGraph, unsigned int srcVertex, unsigned int* level) {

    float elapsedTime;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate GPU memory
    cudaEventRecord(start);
    CSRGraph csrGraph_d;
    csrGraph_d.numVertices = csrGraph.numVertices;
    csrGraph_d.numEdges = csrGraph.numEdges;
    cudaMalloc((void**) &csrGraph_d.srcPtrs, (csrGraph_d.numVertices + 1)*sizeof(unsigned int));
    cudaMalloc((void**) &csrGraph_d.dst, csrGraph_d.numEdges*sizeof(unsigned int));
    unsigned int* level_d;
    cudaMalloc((void**) &level_d, csrGraph_d.numVertices*sizeof(unsigned int));
    unsigned int* buffer1_d;
    cudaMalloc((void**) &buffer1_d, csrGraph_d.numVertices*sizeof(unsigned int));
    unsigned int* buffer2_d;
    cudaMalloc((void**) &buffer2_d, csrGraph_d.numVertices*sizeof(unsigned int));
    unsigned int* numCurrFrontier_d;
    cudaMalloc((void**) &numCurrFrontier_d, sizeof(unsigned int));
    unsigned int* prevFrontier_d = buffer1_d;
    unsigned int* currFrontier_d = buffer2_d;
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Allocation time: %.3f ms\n", elapsedTime);

    // Copy data to GPU
    cudaEventRecord(start);
    cudaMemcpy(csrGraph_d.srcPtrs, csrGraph.srcPtrs, (csrGraph_d.numVertices + 1)*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(csrGraph_d.dst, csrGraph.dst, csrGraph_d.numEdges*sizeof(unsigned int), cudaMemcpyHostToDevice);
    level[srcVertex] = 0;
    cudaMemcpy(level_d, level, csrGraph_d.numVertices*sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(prevFrontier_d, &srcVertex, sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy to GPU time: %.3f ms\n", elapsedTime);

    // Call kernel
    cudaEventRecord(start);
    unsigned int numPrevFrontier = 1;
    unsigned int numThreadsPerBlock = 256;
    for(unsigned int currLevel = 1; numPrevFrontier > 0; ++currLevel) {

        // Visit vertices in previous frontier
        cudaMemset(numCurrFrontier_d, 0, sizeof(unsigned int));
        unsigned int numBlocks = (numPrevFrontier + numThreadsPerBlock - 1)/numThreadsPerBlock;
        bfs_kernel <<< numBlocks, numThreadsPerBlock >>> (csrGraph_d, level_d, prevFrontier_d, currFrontier_d, numPrevFrontier, numCurrFrontier_d, currLevel);

        // Swap buffers
        unsigned int* tmp = prevFrontier_d;
        prevFrontier_d = currFrontier_d;
        currFrontier_d = tmp;
        cudaMemcpy(&numPrevFrontier, numCurrFrontier_d, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("\033[1;32mKernel time: %.3f ms\033[0m\n", elapsedTime);

    // Copy data from GPU
    cudaEventRecord(start);
    cudaMemcpy(level, level_d, csrGraph_d.numVertices*sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Copy from GPU time: %.3f ms\n", elapsedTime);

    // Free GPU memory
    cudaEventRecord(start);
    cudaFree(csrGraph_d.srcPtrs);
    cudaFree(csrGraph_d.dst);
    cudaFree(level_d);
    cudaFree(buffer1_d);
    cudaFree(buffer2_d);
    cudaFree(numCurrFrontier_d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Deallocation time: %.3f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

}

