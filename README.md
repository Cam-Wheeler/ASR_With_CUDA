# ASR with CUDA

I wrote this to learn CUDA by actually using it, not by reading about it.

The kernels are not the best. This is not a production ASR stack. It is just CUDA by writing it: take a real model, write the kernels, measure them, then try the next obvious optimization and see what happens.

This started from the ML Systems course at the University of Edinburgh. The coursework used Triton or CuTile. I used that as an excuse to write raw CUDA from scratch for the GLM ASR model.

## Results

Same workload, wall-clock runtime:

| Implementation | Runtime |
|---|---|
| PyTorch | 1106.83ms |
| This code (best) | 5638.1ms |

PyTorch is about 5x faster. That gap is the point of the exercise. I have learned exactly why we use the kernels the CUDA wizards at NVIDIA now that I have paid for every naive global-memory load myself lol.

## What I tried

### 1. Naive kernels — 7812.8ms

First pass: write the ops, get a correct answer, do not get clever.

- SiLU
- GELU
- RoPE frequencies
- Embedding
- Encoder conv
- Attention scores
- Attention output
- RMSNorm
- Softmax
- Softmax in-place
- LayerNorm

### 2. Shared memory on attention — 7751.4ms

Load the Q row into shared memory while computing attention scores.

Almost no win. Shared memory is not a free speedup if the launch is still memory-bound and the tile is wrong.

### 3. Tiling on attention — 5638.1ms (best)

Attention was the bottleneck. Tiling changed the memory access pattern more than the shared-memory tweak did.

| Tile size | Runtime |
|---|---|
| 32x32 | 8000.1ms |
| 16x16 | 5638.1ms |

## What I learned

Correct kernels were the easy part. The naive versions already ran the model; they were just slow.

The optimizations only made sense after measuring them. Putting Q in shared memory barely moved the runtime. Tiling helped, but only at 16x16 — 32x32 was slower than doing nothing. Attention was the bottleneck, so that is where the time actually went.

I did not catch PyTorch, and I did not expect to. This was about seeing those costs on a real ASR model instead of reading about occupancy and tiling in the abstract.

I am taking this much further in [cuda_transformer](https://github.com/Cam-Wheeler/cuda_transformer): a Qwen-3 style transformer with custom CUDA kernels. 
