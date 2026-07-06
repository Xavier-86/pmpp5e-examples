
#include "common.h"
#include "timer.h"

void bfs_cpu(COOGraph cooGraph, unsigned int srcVertex, unsigned int* level) {
    level[srcVertex] = 0;
    bool newVertexVisited = true;
    for(unsigned int currLevel = 1; newVertexVisited; ++currLevel) { 
        newVertexVisited = false;
        for(unsigned int edge = 0; edge < cooGraph.numEdges; ++edge) {
            unsigned int vertex = cooGraph.src[edge];
            unsigned int neighbor = cooGraph.dst[edge];
            if(level[vertex] == currLevel - 1) {
                if(level[neighbor] == UINT_MAX) { // Vertex not previously visited
                    level[neighbor] = currLevel;
                    newVertexVisited = true;
                }
            }
        }
    }
}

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

int main(int argc, char**argv) {

    cudaDeviceSynchronize();

    // Allocate memory and initialize data
    Timer timer;
    const char* fileName = (argc > 1)?argv[1]:"data/loc-gowalla_edges.txt";
    COOGraph cooGraph = readCOOGraph(fileName);
    unsigned int* level_cpu = (unsigned int*) malloc(cooGraph.numVertices*sizeof(unsigned int));
    unsigned int* level_gpu = (unsigned int*) malloc(cooGraph.numVertices*sizeof(unsigned int));
    unsigned int srcVertex = 0;
    for(unsigned int i = 0; i < cooGraph.numVertices; ++i) {
        level_cpu[i] = UINT_MAX;
        level_gpu[i] = UINT_MAX;
    }

    // Compute on CPU
    startTime(&timer);
    bfs_cpu(cooGraph, srcVertex, level_cpu);
    stopTime(&timer);
    printElapsedTime(timer, "CPU time", CYAN);

    // Compute on GPU
    startTime(&timer);
    bfs_gpu(cooGraph, srcVertex, level_gpu);
    stopTime(&timer);
    printElapsedTime(timer, "GPU time", DGREEN);

    // Verify result
    for(unsigned int i = 0; i < cooGraph.numVertices; ++i) {
        if(level_cpu[i] != level_gpu[i]) {
            printf("Mismatch detected at vertex %u (CPU result = %u, GPU result = %u)\n", i, level_cpu[i], level_gpu[i]);
            exit(0);
        }
    }

    // Free memory
    freeCOOGraph(cooGraph);
    free(level_cpu);
    free(level_gpu);

    return 0;

}

