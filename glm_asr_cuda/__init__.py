"""
CUDA C Implementation - Raw CUDA kernels via torch.utils.cpp_extension.load()

Key Characteristics:
- Raw CUDA C kernels for core ops (no Triton dependency)
- JIT compiled and cached via load() from separate .cu/.cpp files
- cublas backend for Linear layers (most performant for large matmuls)
"""

import os
import sys

_dir = os.path.dirname(os.path.abspath(__file__))
if _dir not in sys.path:
    sys.path.insert(0, _dir)

from . import layers

# Configure backend and fusion strategies
layers.Linear.BACKEND = "cublas"        # Use CUBLAS backend for Linear layers
layers.MLP.FUSED = False                # No MLP fusion
layers.EncoderMLP.FUSED = False         # No Encoder MLP fusion

from . import model
from . import rope
from . import conv
from . import weight_loader
