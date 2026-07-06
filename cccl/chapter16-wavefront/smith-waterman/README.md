# `smith-waterman` (Chapter 16 - Wavefront)

This directory contains a **Smith-Waterman local sequence alignment** example with multiple variants:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and CUDA `__global__` kernels:
  - Basic antidiagonal kernel
  - Square tiling kernel
  - Hyper (parallelogram) tiling kernel
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/smith-waterman`
- `build/bin/smith-waterman-nvbench`

## Run correctness

```bash
./build/bin/smith-waterman [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R smith-waterman
```

## Run benchmarks

```bash
./build/bin/smith-waterman [benchmark] # cpu benchmark
./build/bin/smith-waterman-nvbench     # gpu benchmark
```
