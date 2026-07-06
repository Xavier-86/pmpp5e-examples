# `convolution` (Chapter 07 - Convolution)

This directory contains a **2D convolution** example:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel with constant memory filter.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernel).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/convolution`
- `build/bin/convolution-nvbench`

## Run correctness

```bash
./build/bin/convolution [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R convolution
```

## Run benchmarks

```bash
./build/bin/convolution [benchmark] # cpu benchmark
./build/bin/convolution-nvbench     # gpu benchmark
```
