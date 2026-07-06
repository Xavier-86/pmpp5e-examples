
#include "common.h"
#include "timer.h"

#include <cuda/std/limits>

#define UNVISITED cuda::std::numeric_limits<unsigned int>::max()

#include <cooperative_groups.h>
using namespace cooperative_groups;

#define PRIVATE_FRONTIER_CAPACITY 1500

#include <cuda/atomic>

__device__ inline unsigned int visitVertexAtomically(unsigned int vertex, unsigned int*level, unsigned int currLevel) {
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> level_ref(level[vertex]);
    unsigned int unvisited = UNVISITED;
    unsigned int visitSuccess = level_ref.compare_exchange_strong(unvisited, currLevel, cuda::memory_order_relaxed, cuda::memory_order_relaxed);
    return visitSuccess;
}

__global__ void bfs_kernel(CSRGraph csrGraph, unsigned int* level, unsigned int* prevFrontier, unsigned int* currFrontier, unsigned int numPrevFrontier, unsigned int* numCurrFrontier) {

    grid_group grid = this_grid();

    for(unsigned int currLevel = 1; numPrevFrontier > 0; ++currLevel) {

        // Initialize private frontier
        __shared__ unsigned int currFrontier_s[PRIVATE_FRONTIER_CAPACITY];
        __shared__ unsigned int numCurrFrontier_s;
        if(threadIdx.x == 0) {
            numCurrFrontier_s = 0;
        }
        __syncthreads();

        // Perform BFS
        for(unsigned int i = grid.thread_rank(); i < numPrevFrontier; i += grid.num_threads()) {
            unsigned int vertex = prevFrontier[i];
            for(unsigned int edge = csrGraph.srcPtrs[vertex]; edge < csrGraph.srcPtrs[vertex + 1]; ++edge) {
                unsigned int neighbor = csrGraph.dst[edge];
                if(visitVertexAtomically(neighbor, level, currLevel)) {
                    cuda::atomic_ref<unsigned int, cuda::thread_scope_block> numCurrFrontier_s_ref(numCurrFrontier_s);
                    unsigned int currFrontierIdx_s = numCurrFrontier_s_ref.fetch_add(1, cuda::memory_order_relaxed);
                    if(currFrontierIdx_s < PRIVATE_FRONTIER_CAPACITY) {
                        currFrontier_s[currFrontierIdx_s] = neighbor;
                    } else {
                        numCurrFrontier_s = PRIVATE_FRONTIER_CAPACITY;
                        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> numCurrFrontier_ref(*numCurrFrontier);
                        unsigned int currFrontierIdx = numCurrFrontier_ref.fetch_add(1, cuda::memory_order_relaxed);
                        currFrontier[currFrontierIdx] = neighbor;
                    }
                }
            }
        }
        __syncthreads();

        // Allocate in public frontier
        __shared__ unsigned int currFrontierStartIdx;
        if(threadIdx.x == 0) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> numCurrFrontier_ref(*numCurrFrontier);
            currFrontierStartIdx = numCurrFrontier_ref.fetch_add(numCurrFrontier_s, cuda::memory_order_relaxed);
        }
        __syncthreads();

        // Commit to public frontier
        for(unsigned int currFrontierIdx_s = threadIdx.x; currFrontierIdx_s < numCurrFrontier_s; currFrontierIdx_s += blockDim.x) {
            unsigned int currFrontierIdx = currFrontierStartIdx + currFrontierIdx_s;
            currFrontier[currFrontierIdx] = currFrontier_s[currFrontierIdx_s];
        }

        // Swap frontiers
        grid.sync();
        numPrevFrontier = *numCurrFrontier;
        grid.sync();
        if(grid.thread_rank() == 0) {
            *numCurrFrontier = 0;
        }
        grid.sync();
        unsigned int* tmp = prevFrontier;
        prevFrontier = currFrontier;
        currFrontier = tmp;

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

    // Set up kernel arguments
    unsigned int numPrevFrontier = 1;
    cudaMemset(numCurrFrontier_d, 0, sizeof(unsigned int));
    void *kernelArgs[] = { (void*)&csrGraph_d, (void*)&level_d, (void*)&prevFrontier_d, (void*)&currFrontier_d, (void*)&numPrevFrontier, (void*)&numCurrFrontier_d };

    // Find number of blocks
    int numThreadsPerBlock = 256;
    int numBlocksPerSM = 0;
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSM, bfs_kernel, numThreadsPerBlock, 0);
    unsigned int numBlocks = deviceProp.multiProcessorCount*numBlocksPerSM;

    // Call kernel
    cudaEventRecord(start);
    cudaLaunchCooperativeKernel((void*)bfs_kernel, numBlocks, numThreadsPerBlock, kernelArgs);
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

