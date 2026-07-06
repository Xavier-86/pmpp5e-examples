
#include "common.h"
#include "timer.h"

void bfs_cpu(CSCGraph cscGraph, unsigned int srcVertex, unsigned int* level) {
    level[srcVertex] = 0;
    bool newVertexVisited = true;
    for(unsigned int currLevel = 1; newVertexVisited; ++currLevel) { 
        newVertexVisited = false;
        for(unsigned int vertex = 0; vertex < cscGraph.numVertices; ++vertex) {
            if(level[vertex] == UINT_MAX) { // Vertex not previously visited
                for(unsigned int edge = cscGraph.dstPtrs[vertex]; edge < cscGraph.dstPtrs[vertex + 1]; ++edge) {
                    unsigned int neighbor = cscGraph.src[edge];
                    if(level[neighbor] == currLevel - 1) {
                        level[vertex] = currLevel;
                        newVertexVisited = true;
                        break;
                    }
                }
            }
        }
    }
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

struct CSCGraph coo2csc(struct COOGraph cooGraph) {

    struct CSCGraph cscGraph;

    // Initialize fields
    cscGraph.numVertices = cooGraph.numVertices;
    cscGraph.numEdges = cooGraph.numEdges;
    cscGraph.dstPtrs = (unsigned int*) malloc((cscGraph.numVertices + 1)*sizeof(unsigned int));
    cscGraph.src = (unsigned int*) malloc(cscGraph.numEdges*sizeof(unsigned int));

    // Histogram vertices
    memset(cscGraph.dstPtrs, 0, (cscGraph.numVertices + 1)*sizeof(unsigned int));
    for(unsigned int i = 0; i < cooGraph.numEdges; ++i) {
        unsigned int vertex = cooGraph.dst[i];
        cscGraph.dstPtrs[vertex]++;
    }

    // Prefix sum dstPtrs
    unsigned int sumBeforeNextRow = 0;
    for(unsigned int vertex = 0; vertex < cscGraph.numVertices; ++vertex) {
        unsigned int sumBeforeRow = sumBeforeNextRow;
        sumBeforeNextRow += cscGraph.dstPtrs[vertex];
        cscGraph.dstPtrs[vertex] = sumBeforeRow;
    }
    cscGraph.dstPtrs[cscGraph.numVertices] = sumBeforeNextRow;

    // Bin the nonzeros
    for(unsigned int i = 0; i < cooGraph.numEdges; ++i) {
        unsigned int vertex = cooGraph.dst[i];
        unsigned int edgeIdx = cscGraph.dstPtrs[vertex]++;
        cscGraph.src[edgeIdx] = cooGraph.src[i];
    }

    // Restore dstPtrs
    for(unsigned int vertex = cscGraph.numVertices - 1; vertex > 0; --vertex) {
        cscGraph.dstPtrs[vertex] = cscGraph.dstPtrs[vertex - 1];
    }
    cscGraph.dstPtrs[0] = 0;

    return cscGraph;

}

void freeCSCGraph(struct CSCGraph cscGraph) {
    free(cscGraph.dstPtrs);
    free(cscGraph.src);
}

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    const char* fileName = (argc > 1)?argv[1]:"data/loc-gowalla_edges.txt";
    COOGraph cooGraph = readCOOGraph(fileName);
    CSCGraph cscGraph = coo2csc(cooGraph);
    unsigned int* level_cpu = (unsigned int*) malloc(cscGraph.numVertices*sizeof(unsigned int));
    unsigned int* level_gpu = (unsigned int*) malloc(cscGraph.numVertices*sizeof(unsigned int));
    unsigned int srcVertex = 0;
    for(unsigned int i = 0; i < cscGraph.numVertices; ++i) {
        level_cpu[i] = UINT_MAX;
        level_gpu[i] = UINT_MAX;
    }

    // Compute on CPU
    startTime(&timer);
    bfs_cpu(cscGraph, srcVertex, level_cpu);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    bfs_gpu(cscGraph, srcVertex, level_gpu);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int i = 0; i < cscGraph.numVertices; ++i) {
        if(level_cpu[i] != level_gpu[i]) {
            printf("Mismatch detected at vertex %u (CPU result = %u, GPU result = %u)\n", i, level_cpu[i], level_gpu[i]);
            exit(0);
        }
    }

    // Free memory
    freeCOOGraph(cooGraph);
    freeCSCGraph(cscGraph);
    free(level_cpu);
    free(level_gpu);

    return 0;

}

