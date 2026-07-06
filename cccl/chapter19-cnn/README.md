# `cnn` (Chapter 19 - Convolutional Neural Networks)

This directory contains a **convolutional layer (CNN forward pass)** example:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel using im2col + GEMM approach.
- [`src/problem_size.hpp`](src/problem_size.hpp): Problem size definitions.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernel).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/cnn`
- `build/bin/cnn-nvbench`

## Run correctness

```bash
./build/bin/cnn [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R cnn
```

## Run benchmarks

```bash
./build/bin/cnn [benchmark] # cpu benchmark
./build/bin/cnn-nvbench     # gpu benchmark
```
