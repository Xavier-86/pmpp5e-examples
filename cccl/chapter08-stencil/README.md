# `stencil` (Chapter 08 - Stencil)

This directory contains a **3D stencil** example with multiple optimization variants:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementation and CUDA `__global__` kernels:
  - Basic kernel (no shared memory)
  - Shared memory kernel
  - Shared memory with coarsening
  - Register tiling with coarsening
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/stencil`
- `build/bin/stencil-nvbench`

## Run correctness

```bash
./build/bin/stencil [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R stencil
```

## Run benchmarks

```bash
./build/bin/stencil [benchmark] # cpu benchmark
./build/bin/stencil-nvbench     # gpu benchmark
```
