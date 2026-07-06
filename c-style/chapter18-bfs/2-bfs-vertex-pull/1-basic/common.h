
struct CSCGraph {
    unsigned int numVertices;
    unsigned int numEdges;
    unsigned int* dstPtrs;
    unsigned int* src;
};

void bfs_gpu(CSCGraph cscGraph, unsigned int srcVertex, unsigned int* level);

