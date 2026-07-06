# Wavefront Algorithms (Chapter 16 - Wavefront)

This directory contains **wavefront parallel algorithms** organized in subdirectories:

## Subdirectories

- [`floyd-warshall/`](floyd-warshall/README.md): Floyd-Warshall All-Pairs Shortest Path algorithm
- [`smith-waterman/`](smith-waterman/README.md): Smith-Waterman local sequence alignment algorithm

## Build

All binaries are emitted under `build/bin/`:

- `build/bin/floyd-warshall`, `build/bin/floyd-warshall-nvbench`
- `build/bin/smith-waterman`, `build/bin/smith-waterman-nvbench`

## Run all tests (via CTest)

```bash
ctest --test-dir build -R floyd-warshall
ctest --test-dir build -R smith-waterman
```
