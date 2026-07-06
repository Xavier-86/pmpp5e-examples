# CCCL-Based Code

The `cccl/` directory contains CUDA examples based on the *Programming Massively Parallel Processors (PMPP)* book, rewritten from the original C-style code into modern C++ using [NVIDIA CCCL](https://github.com/NVIDIA/cccl), which comprises `CUB`, `Thrust`, and `libcu++` libraries. Each `chapter<N>-<Topic>` folder maps to a PMPP chapter/topic, with shared helpers in `cccl_common/`.

### Subdirectories

- [`chapter02-cuda-intro/`](chapter02-cuda-intro/): Vector addition - CUDA introduction
- [`chapter03-multidimensional/`](chapter03-multidimensional/): Multidimensional grids: blur, RGB-to-grayscale, matrix multiplication
- [`chapter05-matrix-multiplication-tiling/`](chapter05-matrix-multiplication-tiling/): Matrix multiplication with shared memory tiling
- [`chapter06-performance/`](chapter06-performance/): Performance analysis and optimization techniques
- [`chapter07-convolution/`](chapter07-convolution/): 2D convolution with constant memory
- [`chapter08-stencil/`](chapter08-stencil/): 3D stencil with shared memory and register tiling
- [`chapter09-histogram/`](chapter09-histogram/): Histogram with atomics and privatization
- [`chapter10-reduction/`](chapter10-reduction/): Parallel reduction with tree, warp shuffle, and coarsening
- [`chapter11-scan/`](chapter11-scan/): Prefix sum: Kogge-Stone and Brent-Kung algorithms
- [`chapter12-filter/`](chapter12-filter/): Stream compaction with atomic and scan-based approaches
- [`chapter13-merge/`](chapter13-merge/): Merge sorted arrays with co-rank and tiling
- [`chapter14-sorting/`](chapter14-sorting/): Odd-even transposition sort
- [`chapter15-advanced-matrix-mul/`](chapter15-advanced-matrix-mul/): Advanced matrix multiplication: thread/warp tiling, pipelining
- [`chapter16-wavefront/`](chapter16-wavefront/): Wavefront algorithms: Floyd-Warshall, Smith-Waterman
- [`chapter17-spmv/`](chapter17-spmv/): Sparse matrix-vector multiplication: COO, CSR, ELL, JDS
- [`chapter18-bfs/`](chapter18-bfs/): Breadth-first search: push, pull, direction-optimizing
- [`chapter19-cnn/`](chapter19-cnn/): CNN convolutional layer with im2col + GEMM
- [`chapter20-llm/`](chapter20-llm/): Flash Attention for LLM inference
- [`chapter21-potential/`](chapter21-potential/): Electrostatic potential: atom-centric and grid-centric
- [`data/`](data/): Sample sparse matrices in Matrix Market format
- [`cccl_common/`](cccl_common/): Shared helper utilities (host/kernel utils, mdspan, nvbench)

### Prerequisites

* [CMake](https://cmake.org/):

  - v3.18 is the minimum version. It requires manual GPU architecture specification, for example `CUDA_ARCHITECTURES=80-real`.
  - v3.24 allows to automatically set the GPU architeture `CUDA_ARCHITECTURES=native`.

* [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) v12+.
* C++17/C++20 compiler: gcc-7+, clang-14+, MSVC 2019 19.2+.

### Compile

```bash
export CMAKE_GENERATOR=Ninja # if ninja is available

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Run

```bash
cd build/bin
./reduction-tree         # correctness and CPU benchmarking
./reduction-tree-nvbench # GPU benchmarking
```

### Test

```bash
cd build
make test # or 'ninja test'
```
