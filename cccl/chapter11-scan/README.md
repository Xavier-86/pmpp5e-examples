# `scan` (Chapter 11 - Scan / Prefix Sum)

This directory contains **parallel scan (prefix sum)** examples with multiple algorithms:

- [`src/scan_common.cuh`](src/scan_common.cuh): Common scan utilities (warp scan, block scan, inter-block scan).
- [`src/kogge-stone/`](src/kogge-stone/): Kogge-Stone scan implementations:
  - [`scan_scan_accumulate_kernel.cuh`](src/kogge-stone/scan_scan_accumulate_kernel.cuh): Scan-scan-accumulate pattern
  - [`reduce_scan_scan_kernel.cuh`](src/kogge-stone/reduce_scan_scan_kernel.cuh): Reduce-scan-scan pattern
- [`src/brent-kung/`](src/brent-kung/): Brent-Kung scan implementations:
  - [`scan_scan_accumulate_kernel.cuh`](src/brent-kung/scan_scan_accumulate_kernel.cuh): Scan-scan-accumulate pattern
  - [`reduce_scan_scan_kernel.cuh`](src/brent-kung/reduce_scan_scan_kernel.cuh): Reduce-scan-scan pattern
- [`src/exclusive_sum/`](src/exclusive_sum/): Exclusive sum implementation

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/scan`
- `build/bin/scan-nvbench`

## Run correctness

```bash
./build/bin/scan [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R scan
```

## Run benchmarks

```bash
./build/bin/scan [benchmark] # cpu benchmark
./build/bin/scan-nvbench     # gpu benchmark
```
