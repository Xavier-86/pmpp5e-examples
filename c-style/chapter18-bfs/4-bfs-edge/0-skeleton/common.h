
struct COOGraph {
    unsigned int numVertices;
    unsigned int numEdges;
    unsigned int* src;
    unsigned int* dst;
};

void bfs_gpu(COOGraph cooGraph, unsigned int srcVertex, unsigned int* level);

