# `matrix_multiplication` (Chapter 03 - multidimensional)

This directory contains a **matrix multiplication** example:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernel).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/matrix_multiplication`
- `build/bin/matrix_multiplication-nvbench`

## Run correctness

```bash
./build/bin/matrix_multiplication [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R matrix_multiplication
```

## Run benchmarks

```bash
./build/bin/matrix_multiplication [benchmark] # cpu benchmark
./build/bin/matrix_multiplication-nvbench     # gpu benchmark
```
