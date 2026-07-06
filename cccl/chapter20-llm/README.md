# `llm` (Chapter 20 - Large Language Models)

This directory contains **Flash Attention** examples for LLM inference:

- [`src/flash_attention_forward_cpu.h`](src/flash_attention_forward_cpu.h): CPU reference implementation.
- [`src/flash_attention_forward_baseline_kernel.cuh`](src/flash_attention_forward_baseline_kernel.cuh): Baseline GPU implementation with separate matrix multiplication and softmax kernels.
- [`src/flash_attention_forward_version1_kernel.cuh`](src/flash_attention_forward_version1_kernel.cuh): Fused Flash Attention kernel (version 1).
- [`src/main.cu`](src/main.cu): Catch2 correctness checks (CPU vs custom kernels).
- [`src/benchmark.cu`](src/benchmark.cu): NVBench microbenchmarks (custom kernels).

## Build

Binaries are emitted under `build/bin/`:

- `build/bin/llm`
- `build/bin/llm-nvbench`

## Run correctness

```bash
./build/bin/llm [correctness]
```

## Run compute-sanitizer tests (via CTest)

```bash
ctest --test-dir build -R llm
```

## Run benchmarks

```bash
./build/bin/llm [benchmark] # cpu benchmark
./build/bin/llm-nvbench     # gpu benchmark
```
