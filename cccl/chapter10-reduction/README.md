# `reduction` (Chapter 10 - Reduction)

This directory contains a **parallel reduction (sum)** example with multiple optimization variants:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and CUDA `__global__` kernels:
  - Atomic reduction kernel
  - Tree reduction kernel
  - Divergence-optimized kernel
  - Shared memory kernel
  - Warp shuffle kernel
  - Two-stage kernel with warp shuffle
  - Coarsening kernel
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/reduction`
- `build/bin/reduction-nvbench`

## Run correctness

```bash
./build/bin/reduction [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R reduction
```

## Run benchmarks

```bash
./build/bin/reduction [benchmark] # cpu benchmark
./build/bin/reduction-nvbench     # gpu benchmark
```
