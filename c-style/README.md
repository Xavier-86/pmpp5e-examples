# C-Style Code

The `c-style/` directory contains CUDA examples from the *Programming Massively Parallel Processors (PMPP)* textbook written using C++ but mostly in C style as presented in the textbook.

### Subdirectories

- [`chapter02-cuda-intro/`](chapter02-cuda-intro/): Vector addition
- [`chapter03-multidimensional/`](chapter03-multidimensional/): RGB-to-grayscale, image blur, matrix multiplication
- [`chapter05-matrix-multiplication-tiling/`](chapter05-matrix-multiplication-tiling/): Matrix multiplication with shared memory tiling
- [`chapter06-performance/`](chapter06-performance/): Vector addition with vector loads
- [`chapter07-convolution/`](chapter07-convolution/): 2D convolution with constant memory
- [`chapter08-stencil/`](chapter08-stencil/): 3D stencil with shared memory and register tiling
- [`chapter09-histogram/`](chapter09-histogram/): Histogram with atomics and privatization
- [`chapter10-reduction/`](chapter10-reduction/): Parallel reduction with tree, warp shuffle, and coarsening
- [`chapter11-scan/`](chapter11-scan/): Prefix sum with tiling, warp shuffle, coarsening, and unidirectional synchronization
- [`chapter12-filter/`](chapter12-filter/): Unstable filter with atomics and stable filter with scan
- [`chapter13-merge/`](chapter13-merge/): Merge sorted arrays with co-rank, tiling, and coarsening
- [`chapter14-sorting/`](chapter14-sorting/): Odd-even transposition sort
- [`chapter15-advanced-matrix-mul/`](chapter15-advanced-matrix-mul/): Advanced optimizations for matrix multiplication
- [`chapter16-wavefront/`](chapter16-wavefront/): Wavefront algorithms: Floyd-Warshall, Smith-Waterman
- [`chapter17-spmv/`](chapter17-spmv/): Sparse matrix-vector multiplication: COO, CSR, ELL, JDS
- [`chapter18-bfs/`](chapter18-bfs/): Breadth-first search: vertex-centric push, vertex-centric pull, direction-optimized, edge-centric, frontier-based
- [`chapter19-cnn/`](chapter19-cnn/): CNN convolutional layer with im2col + GEMM
- [`chapter20-llm/`](chapter20-llm/): Flash Attention for LLM inference
- [`chapter21-potential/`](chapter21-potential/): Electrostatic potential: atom-centric and grid-centric

### Prerequisites

* [CUDA toolkit](https://developer.nvidia.com/cuda-downloads)
    * Most examples work with any supported version of CUDA
    * Examples that use `cuda::std::atomic` require later versions depending on the datatype

### Compile

Each example is standalone with its own Makefile and can be compiled as follows:

```bash
make
```

### Run

After compiling an example, the executable appears in the same directory and can be executed with default parameters as follows:

```bash
./example
```
Most examples also support passing custom parameters via the command line.

When an example is run, it executes the sequential CPU code and the parallel GPU code, and compares the output to verify correctness. It also times both and prints their execution time.

No measures are taken in the code examples to avoid timing the lazy loading of kernels. To avoid the latency of lazy loading showing up in the reported times, eager loading can be enabled as follows:
```bash
# In the shell session
export CUDA_MODULE_LOADING=EAGER
./example

# For the specific run
CUDA_MODULE_LOADING=EAGER ./example
```

