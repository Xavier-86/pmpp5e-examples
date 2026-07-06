# `blur` (Chapter 03 - Multidimensional)

This directory contains a **2D image blur** example:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernel) + Catch2 microbenchmarks for CPU.
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/blur`
- `build/bin/blur-nvbench`

## Run correctness

```bash
./build/bin/blur [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R blur
```

## Run benchmarks

```bash
./build/bin/blur [benchmark] # cpu benchmark
./build/bin/blur-nvbench     # gpu benchmark
```
