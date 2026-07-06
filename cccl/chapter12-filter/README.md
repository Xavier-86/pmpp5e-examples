# `filter` (Chapter 12 - Filter / Stream Compaction)

This directory contains a **filter (stream compaction)** example with multiple variants:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and CUDA `__global__` kernels:
  - Unstable filter with atomic operations
  - Unstable filter with warp coalescing
  - Unstable filter with cooperative groups
  - Unstable filter with shared memory privatization
  - Unstable filter with privatization and coarsening
  - Stable filter with scan-based approach
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/filter`
- `build/bin/filter-nvbench`

## Run correctness

```bash
./build/bin/filter [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R filter
```

## Run benchmarks

```bash
./build/bin/filter [benchmark] # cpu benchmark
./build/bin/filter-nvbench     # gpu benchmark
```
