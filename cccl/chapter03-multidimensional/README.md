# Multidimensional Grids and Data (Chapter 03 - Multidimensional)

This directory contains **multidimensional kernel** examples organized in subdirectories:

## Subdirectories

- [`blur/`](blur/): 2D image blur
- [`rgb2gray/`](rgb2gray/): RGB-to-grayscale conversion
- [`matrix-multiplication/`](matrix-multiplication/): Basic matrix multiplication

## Build

All binaries are emitted under `build/bin/`:

- `build/bin/blur`, `build/bin/blur-nvbench`
- `build/bin/rgb2gray`, `build/bin/rgb2gray-nvbench`
- `build/bin/matrix_multiplication`, `build/bin/matrix_multiplication-nvbench`

## Run all tests (via CTest)

```bash
ctest --test-dir build -R blur
ctest --test-dir build -R rgb2gray
ctest --test-dir build -R matrix_multiplication
```
