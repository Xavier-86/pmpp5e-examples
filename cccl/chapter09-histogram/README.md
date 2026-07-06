# `histogram` (Chapter 09 - Histogram)

This directory contains a **histogram** example with multiple optimization variants:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and CUDA `__global__` kernels:
  - Basic kernel with atomic operations
  - Shared memory privatization kernel
  - Coarsening kernel
  - Distributed shared memory kernel (compute capability 9.0+)
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/histogram`
- `build/bin/histogram-nvbench`

## Run correctness

```bash
./build/bin/histogram [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R histogram
```

## Run benchmarks

```bash
./build/bin/histogram [benchmark] # cpu benchmark
./build/bin/histogram-nvbench     # gpu benchmark
```
