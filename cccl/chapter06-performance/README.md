# `vecadd_performance` (Chapter 06 - Performance)

This directory contains a **vector addition** example:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs Thrust vs custom kernel).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel vs Thrust).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/vecadd_performance`
- `build/bin/vecadd_performance-nvbench`

## Run correctness

```bash
./build/bin/vecadd_performance [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R vecadd_performance
```

## Run benchmarks

```bash
./build/bin/vecadd_performance [benchmark] # cpu benchmark
./build/bin/vecadd_performance-nvbench     # gpu benchmark
```
