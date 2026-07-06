# `sort` (Chapter 14 - Sorting)

This directory contains an **odd-even transposition sort** example:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernel).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/sort`
- `build/bin/sort-nvbench`

## Run correctness

```bash
./build/bin/sort [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R sort
```

## Run benchmarks

```bash
./build/bin/sort [benchmark] # cpu benchmark
./build/bin/sort-nvbench     # gpu benchmark
```
