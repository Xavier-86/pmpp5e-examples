# `matrix_multiplication_advanced` (Chapter 15 - Advanced Matrix Multiplication)

This directory contains **advanced matrix multiplication** examples with multiple optimization techniques:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and CUDA `__global__` kernels:
  - Basic shared memory tiling
  - Single thread tiling (8x8 per thread)
  - Multiple thread tiling (4x4 tiles, multiple per thread)
  - Multiple thread tiling with register reuse
  - Warp tiling with shuffle instructions
  - Warp and thread tiling combined
  - Software pipelining with double buffering
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels vs cuBLAS).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/matrix_multiplication_advanced`
- `build/bin/matrix_multiplication_advanced-nvbench`

## Run correctness

```bash
./build/bin/matrix_multiplication_advanced [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R matrix_multiplication_advanced
```

## Run benchmarks

```bash
./build/bin/matrix_multiplication_advanced [benchmark] # cpu benchmark
./build/bin/matrix_multiplication_advanced-nvbench     # gpu benchmark
```
