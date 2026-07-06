# `floyd-warshall` (Chapter 16 - Wavefront)

This directory contains a **Floyd-Warshall All-Pairs Shortest Path** example:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernel).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/floyd-warshall`
- `build/bin/floyd-warshall-nvbench`

## Run correctness

```bash
./build/bin/floyd-warshall [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R floyd-warshall
```

## Run benchmarks

```bash
./build/bin/floyd-warshall [benchmark] # cpu benchmark
./build/bin/floyd-warshall-nvbench     # gpu benchmark
```
