
#include "common.h"
#include "timer.h"

void bfs_cpu(CSRGraph csrGraph, unsigned int srcVertex, unsigned int* level) {

    // Initialize frontier double buffers
    unsigned int* buffer1 = (unsigned int*) malloc(csrGraph.numVertices*sizeof(unsigned int));
    unsigned int* buffer2 = (unsigned int*) malloc(csrGraph.numVertices*sizeof(unsigned int));
    unsigned int* prevFrontier = buffer1;
    unsigned int* currFrontier = buffer2;

    // Run BFS
    level[srcVertex] = 0;
    prevFrontier[0] = srcVertex;
    unsigned int numPrevFrontier = 1;
    for(unsigned int currLevel = 1; numPrevFrontier > 0; ++currLevel) { 

        // Visit vertices in the previous frontier
        unsigned int numCurrFrontier = 0;
        for(unsigned int i = 0; i < numPrevFrontier; ++i) {
            unsigned int vertex = prevFrontier[i];
            if(level[vertex] == currLevel - 1) {
                for(unsigned int edge = csrGraph.srcPtrs[vertex]; edge < csrGraph.srcPtrs[vertex + 1]; ++edge) {
                    unsigned int neighbor = csrGraph.dst[edge];
                    if(level[neighbor] == UINT_MAX) { // Vertex not previously visited
                        level[neighbor] = currLevel;
                        currFrontier[numCurrFrontier] = neighbor;
                        ++numCurrFrontier;
                    }
                }
            }
        }

        // Swap buffers
        unsigned int* tmp = prevFrontier;
        prevFrontier = currFrontier;
        currFrontier = tmp;
        numPrevFrontier = numCurrFrontier;

    }

    // Free double buffers
    free(buffer1);
    free(buffer2);

}

struct COOGraph {
    unsigned int numVertices;
    unsigned int numEdges;
    unsigned int* src;
    unsigned int* dst;
};

struct COOGraph readCOOGraph(const char* fileName) {

    struct COOGraph cooGraph;

    // Initialize fields
    FILE* fp = fopen(fileName, "r");
    int x = 1;
    x |= fscanf(fp, "%u", &cooGraph.numVertices);
    x |= fscanf(fp, "%u", &cooGraph.numEdges);
    cooGraph.src = (unsigned int*) malloc(cooGraph.numEdges*sizeof(unsigned int));
    cooGraph.dst = (unsigned int*) malloc(cooGraph.numEdges*sizeof(unsigned int));

    // Read the nonzeros
    for(unsigned int i = 0; i < cooGraph.numEdges; ++i) {
        x |= fscanf(fp, "%u", &cooGraph.src[i]);
        x |= fscanf(fp, "%u", &cooGraph.dst[i]);
    }

    return cooGraph;

}

void freeCOOGraph(struct COOGraph cooGraph) {
    free(cooGraph.src);
    free(cooGraph.dst);
}

struct CSRGraph coo2csr(struct COOGraph cooGraph) {

    struct CSRGraph csrGraph;

    // Initialize fields
    csrGraph.numVertices = cooGraph.numVertices;
    csrGraph.numEdges = cooGraph.numEdges;
    csrGraph.srcPtrs = (unsigned int*) malloc((csrGraph.numVertices + 1)*sizeof(unsigned int));
    csrGraph.dst = (unsigned int*) malloc(csrGraph.numEdges*sizeof(unsigned int));

    // Histogram vertices
    memset(csrGraph.srcPtrs, 0, (csrGraph.numVertices + 1)*sizeof(unsigned int));
    for(unsigned int i = 0; i < cooGraph.numEdges; ++i) {
        unsigned int vertex = cooGraph.src[i];
        csrGraph.srcPtrs[vertex]++;
    }

    // Prefix sum srcPtrs
    unsigned int sumBeforeNextRow = 0;
    for(unsigned int vertex = 0; vertex < csrGraph.numVertices; ++vertex) {
        unsigned int sumBeforeRow = sumBeforeNextRow;
        sumBeforeNextRow += csrGraph.srcPtrs[vertex];
        csrGraph.srcPtrs[vertex] = sumBeforeRow;
    }
    csrGraph.srcPtrs[csrGraph.numVertices] = sumBeforeNextRow;

    // Bin the nonzeros
    for(unsigned int i = 0; i < cooGraph.numEdges; ++i) {
        unsigned int vertex = cooGraph.src[i];
        unsigned int edgeIdx = csrGraph.srcPtrs[vertex]++;
        csrGraph.dst[edgeIdx] = cooGraph.dst[i];
    }

    // Restore srcPtrs
    for(unsigned int vertex = csrGraph.numVertices - 1; vertex > 0; --vertex) {
        csrGraph.srcPtrs[vertex] = csrGraph.srcPtrs[vertex - 1];
    }
    csrGraph.srcPtrs[0] = 0;

    return csrGraph;

}

void freeCSRGraph(struct CSRGraph csrGraph) {
    free(csrGraph.srcPtrs);
    free(csrGraph.dst);
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    const char* fileName = (argc > 1)?argv[1]:"data/loc-gowalla_edges.txt";
    COOGraph cooGraph = readCOOGraph(fileName);
    CSRGraph csrGraph = coo2csr(cooGraph);
    unsigned int* level_cpu = (unsigned int*) malloc(csrGraph.numVertices*sizeof(unsigned int));
    unsigned int* level_gpu = (unsigned int*) malloc(csrGraph.numVertices*sizeof(unsigned int));
    unsigned int srcVertex = 0;
    for(unsigned int i = 0; i < csrGraph.numVertices; ++i) {
        level_cpu[i] = UINT_MAX;
        level_gpu[i] = UINT_MAX;
    }

    // Compute on CPU
    startTime(&timer);
    bfs_cpu(csrGraph, srcVertex, level_cpu);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    bfs_gpu(csrGraph, srcVertex, level_gpu);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int i = 0; i < csrGraph.numVertices; ++i) {
        if(level_cpu[i] != level_gpu[i]) {
            printf("Mismatch detected at vertex %u (CPU result = %u, GPU result = %u)\n", i, level_cpu[i], level_gpu[i]);
            exit(0);
        }
    }

    // Free memory
    freeCOOGraph(cooGraph);
    freeCSRGraph(csrGraph);
    free(level_cpu);
    free(level_gpu);

    return 0;

}

