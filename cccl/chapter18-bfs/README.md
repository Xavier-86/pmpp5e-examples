# `bfs` (Chapter 18 - Breadth-First Search)

This directory contains **breadth-first search (BFS)** examples with multiple traversal strategies:

## Direct Traversal

- [`direct_traversal/bfs_push_kernel.cuh`](direct_traversal/bfs_push_kernel.cuh), [`direct_traversal/bfs_push.cu`](direct_traversal/bfs_push.cu): Push-based (top-down) BFS
- [`direct_traversal/bfs_pull_kernel.cuh`](direct_traversal/bfs_pull_kernel.cuh), [`direct_traversal/bfs_pull.cu`](direct_traversal/bfs_pull.cu): Pull-based (bottom-up) BFS
- [`direct_traversal/bfs_direction_optimizing_kernel.cuh`](direct_traversal/bfs_direction_optimizing_kernel.cuh), [`direct_traversal/bfs_direction_optimizing.cu`](direct_traversal/bfs_direction_optimizing.cu): Direction-optimizing BFS
- [`direct_traversal/bfs_edge_centric_kernel.cuh`](direct_traversal/bfs_edge_centric_kernel.cuh), [`direct_traversal/bfs_edge_centric.cu`](direct_traversal/bfs_edge_centric.cu): Edge-centric BFS
- [`direct_traversal/benchmark.cu`](direct_traversal/benchmark.cu): NVBench microbenchmarks for direct traversal variants

## Frontier-Based

- [`frontier/bfs_frontier_kernel.cuh`](frontier/bfs_frontier_kernel.cuh), [`frontier/bfs_frontier.cu`](frontier/bfs_frontier.cu): Frontier-based BFS
- [`frontier/benchmark.cu`](frontier/benchmark.cu): NVBench microbenchmarks for frontier-based variant

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/bfs`
- `build/bin/bfs-nvbench`

## Run correctness

```bash
./build/bin/bfs [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R bfs
```

## Run benchmarks

```bash
./build/bin/bfs [benchmark] # cpu benchmark
./build/bin/bfs-nvbench     # gpu benchmark
```
