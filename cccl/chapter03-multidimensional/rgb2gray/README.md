# `rgb2gray` (Chapter 03 - multidimensional)

This directory contains an **RGB-to-grayscale** example using 2D `mdspan`-based indexing:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and the CUDA `__global__` kernel.
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernel) and a CPU benchmark.
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernel).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/rgb2gray`
- `build/bin/rgb2gray-nvbench`

## Run correctness

```bash
./build/bin/rgb2gray [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R rgb2gray
```

## Run benchmarks

```bash
./build/bin/rgb2gray [benchmark] # cpu benchmark
./build/bin/rgb2gray-nvbench     # gpu benchmark
```

