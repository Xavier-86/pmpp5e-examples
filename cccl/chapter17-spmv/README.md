# `spmv` (Chapter 17 - Sparse Matrix-Vector Multiplication)

This directory contains **sparse matrix-vector multiplication (SpMV)** examples with multiple sparse formats:

- [`src/spmv_coo_kernel.cuh`](src/spmv_coo_kernel.cuh), [`src/spmv_coo.cu`](src/spmv_coo.cu): COO (Coordinate) format
- [`src/spmv_csr_kernel.cuh`](src/spmv_csr_kernel.cuh), [`src/spmv_csr.cu`](src/spmv_csr.cu): CSR (Compressed Sparse Row) format
- [`src/spmv_ell_kernel.cuh`](src/spmv_ell_kernel.cuh), [`src/spmv_ell.cu`](src/spmv_ell.cu): ELL (ELLPACK) format
- [`src/spmv_jds_kernel.cuh`](src/spmv_jds_kernel.cuh), [`src/spmv_jds.cu`](src/spmv_jds.cu): JDS (Jagged Diagonal Storage) format
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (all formats).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/spmv`
- `build/bin/spmv-nvbench`

## Run correctness

```bash
./build/bin/spmv [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R spmv
```

## Run benchmarks

```bash
./build/bin/spmv [benchmark] # cpu benchmark
./build/bin/spmv-nvbench     # gpu benchmark
```
