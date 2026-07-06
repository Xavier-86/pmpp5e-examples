# `matrix_multiplication_tiling` (Chapter 05 - Matrix Multiplication Tiling)

This directory contains a **matrix multiplication with tiling** example:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel with shared memory tiling.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernel).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/matrix_multiplication_tiling`
- `build/bin/matrix_multiplication_tiling-nvbench`

## Run correctness

```bash
./build/bin/matrix_multiplication_tiling [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R matrix_multiplication_tiling
```

## Run benchmarks

```bash
./build/bin/matrix_multiplication_tiling [benchmark] # cpu benchmark
./build/bin/matrix_multiplication_tiling-nvbench     # gpu benchmark
```
