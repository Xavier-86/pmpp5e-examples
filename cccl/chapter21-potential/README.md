# `potential` (Chapter 21 - Electrostatic Potential)

This directory contains **electrostatic potential** examples with two parallelization strategies:

- [`src/kernel.cuh`](src/kernel.cuh): CPU reference implementations and CUDA `__global__` kernels:
  - Atom-centric parallelization (parallelize over atoms, atomic updates to grid)
  - Grid-centric parallelization (parallelize over grid points)
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/potential`
- `build/bin/potential-nvbench`

## Run correctness

```bash
./build/bin/potential [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R potential
```

## Run benchmarks

```bash
./build/bin/potential [benchmark] # cpu benchmark
./build/bin/potential-nvbench     # gpu benchmark
```
