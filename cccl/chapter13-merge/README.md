# `merge` (Chapter 13 - Merge)

This directory contains a **merge of two sorted arrays** example with multiple variants:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and CUDA `__global__` kernels:
  - Basic merge kernel with co-rank function
  - Merge with coarsening
  - Merge with shared memory tiling
  - Merge with coarsening and tiling
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/merge`
- `build/bin/merge-nvbench`

## Run correctness

```bash
./build/bin/merge [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R merge
```

## Run benchmarks

```bash
./build/bin/merge [benchmark] # cpu benchmark
./build/bin/merge-nvbench     # gpu benchmark
```
