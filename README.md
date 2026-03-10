### Full Notes Coming Soon...

This project adapts the code written by the team running the ML Systems course at the University of Edinburgh. The original work for students taking the ML Systems course is to implement the kernels in Triton or CuTile. I have decided to take it a step further and try writing my own raw CUDA kernels. 

This repo will document my journey from my first naive attempt all the way down to as close to PyTorches speed as I can. 

Pytorch: 1106.83ms
My Code Best Version (so far...): 5638.1ms

This repo is currently being worked on. There any many improvements to be made, I will update as I go. Once I am done, this README will get a big update explaining everything!!!!

### First Attempt

[x] SiLU Kernel
[x] GELU Kernel
[x] Frequencies for RoPE
[x] Embedding Kernel
[x] Encoder Conv Kernel
[x] Attention Scores Kernel
[x] Attention Output Kernel
[x] RMSNorm Kernel
[x] Softmax Kernel
[x] Softmax In-Place Kernel
[x] Layer-Norm Kernel

Runtime: 7812.8

### Second Attempt

The first adaption to the naive implementation is to add the Q row into shared memory when computing attention.

Runtime: 7751.4

### Third Attempt

We know our attention implementation is the bottleneck, our shared memory loading of Q helped a small amount. But we are still well behind. Lets dig into TILING....

Runtime 1: 8000.1 -> Tile size of 32x32.  
Runtime 2: 5638.1 -> Tile size of 16x16.