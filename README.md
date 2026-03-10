# ASR with CUDA

A project implementing custom CUDA kernels for the GLM ASR model, optimizing performance beyond the naive implementations.

## Overview

This project adapts the code from the ML Systems course at the University of Edinburgh. While the original coursework involves implementing kernels in Triton or CuTile, this repository takes it further by writing raw CUDA kernels from scratch.

The journey documents optimization techniques from initial naive implementations to achieving performance as close as possible to PyTorch's optimized kernels.

## Performance Comparison

| Implementation | Runtime |
|---|---|
| PyTorch | 1106.83ms |
| My Code (Best) | 5638.1ms |

> **Note:** This project is actively being developed with continuous improvements in progress.

## Implementation Progress

### First Attempt - Naive Kernels

Implemented the following kernels:

- [x] SiLU Kernel
- [x] GELU Kernel
- [x] Frequencies for RoPE
- [x] Embedding Kernel
- [x] Encoder Conv Kernel
- [x] Attention Scores Kernel
- [x] Attention Output Kernel
- [x] RMSNorm Kernel
- [x] Softmax Kernel
- [x] Softmax In-Place Kernel
- [x] Layer-Norm Kernel

**Runtime:** 7812.8ms

### Second Attempt - Shared Memory Optimization

Optimized the attention implementation by loading the Q row into shared memory during attention score computation.

**Runtime:** 7751.4ms (marginal improvement)

### Third Attempt - Tiling Strategy

Identified attention as the primary bottleneck. Introduced tiling techniques to improve memory access patterns.

| Tile Size | Runtime |
|---|---|
| 32x32 | 8000.1ms |
| 16x16 | 5638.1ms |