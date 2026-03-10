"""
CUDA C Neural Network Layers
End-to-end implementation using raw CUDA kernels via torch.utils.cpp_extension.load()

*** STUDENT ASSIGNMENT ***
Implement the CUDA kernel bodies in kernels/layers_kernels.cu
All wrapper code and launch configurations are provided.
"""

import math
import os
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.cpp_extension import load

# ============================================================================
# JIT Compile CUDA Kernels (from separate .cu/.cpp files)
# ============================================================================

_dir = os.path.dirname(os.path.abspath(__file__))

_cuda_module = None

def _get_cuda_module():
    global _cuda_module
    if _cuda_module is None:
        _cuda_module = load(
            name="glm_asr_cuda_layers",
            sources=[
                os.path.join(_dir, "kernels", "layers_ops.cu"),
                os.path.join(_dir, "kernels", "layers_kernels.cu"),
            ],
            extra_cuda_cflags=["--use_fast_math", "-O3"],
            verbose=False,
        )
    return _cuda_module


# ============================================================================
# Helper Functions
# ============================================================================

def get_stream():
    """Get current CUDA stream pointer."""
    if torch.cuda.is_available():
        return torch.cuda.current_stream().cuda_stream
    return None


def pad_to_multiple(size: int, multiple: int) -> int:
    """Pad size to be a multiple of the given value."""
    return ((size + multiple - 1) // multiple) * multiple


def next_power_of_two(x: int) -> int:
    """Return the smallest power of two >= x."""
    return 1 << (x - 1).bit_length() if x > 0 else 1


def _is_power_of_two(x: int) -> bool:
    """Check if x is a power of two."""
    return x > 0 and (x & (x - 1)) == 0


# ============================================================================
# Layer Classes
# ============================================================================

class RMSNorm:
    """Root Mean Square Normalization using CUDA with Torch fallback."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = torch.ones(hidden_size, dtype=torch.float32)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            x_f32 = x.to(torch.float32).contiguous()
            if self.weight.device != x.device:
                self.weight = self.weight.to(x.device)
            m = _get_cuda_module()
            return m.rmsnorm_cuda(x_f32, self.weight, self.eps)

        x_float = x.to(torch.float32)
        variance = torch.mean(x_float * x_float, dim=-1, keepdim=True)
        x_normed = x_float * torch.rsqrt(variance + self.eps)
        if self.weight.device != x.device:
            self.weight = self.weight.to(x.device)
        return (self.weight * x_normed).to(x.dtype)


class LayerNorm:
    """Layer Normalization using CUDA with Torch fallback."""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = torch.ones(hidden_size, dtype=torch.float32)
        self.bias = torch.zeros(hidden_size, dtype=torch.float32)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            x_f32 = x.to(torch.float32).contiguous()
            if self.weight.device != x.device:
                self.weight = self.weight.to(x.device)
            if self.bias.device != x.device:
                self.bias = self.bias.to(x.device)
            m = _get_cuda_module()
            return m.layernorm_cuda(x_f32, self.weight, self.bias, self.eps)

        x_float = x.to(torch.float32)
        mean = torch.mean(x_float, dim=-1, keepdim=True)
        variance = torch.var(x_float, dim=-1, keepdim=True, unbiased=False)
        x_normed = (x_float - mean) * torch.rsqrt(variance + self.eps)
        if self.weight.device != x.device:
            self.weight = self.weight.to(x.device)
        if self.bias.device != x.device:
            self.bias = self.bias.to(x.device)
        return (self.weight * x_normed + self.bias).to(x.dtype)


def gelu(x: torch.Tensor) -> torch.Tensor:
    """GELU activation using CUDA kernel."""
    if x.is_cuda:
        x_f32 = x.reshape(-1).contiguous().to(torch.float32)
        m = _get_cuda_module()
        out = m.gelu_cuda(x_f32)
        return out.reshape(x.shape).to(x.dtype)
    return torch.nn.functional.gelu(x)


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU activation using CUDA kernel."""
    if x.is_cuda:
        x_f32 = x.reshape(-1).contiguous().to(torch.float32)
        m = _get_cuda_module()
        out = m.silu_cuda(x_f32)
        return out.reshape(x.shape).to(x.dtype)
    return torch.nn.functional.silu(x)


def get_activation(name: str):
    """Get activation function by name."""
    activations = {"gelu": gelu, "silu": silu}
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}")
    return activations[name]


class Linear:
    """Linear layer with switchable backend (torch/cublas)."""

    TILE_M = 64
    TILE_N = 64
    TILE_K = 32

    BACKEND = "torch"

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias

        self.weight = torch.zeros((out_features, in_features), dtype=torch.float32)
        self.bias_param = torch.zeros(out_features, dtype=torch.float32) if bias else None

        self._weight_t_padded = None
        self._K_padded = None
        self._N_padded = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_torch(x)

    def _forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Torch matmul backend (uses cublas internally)."""
        original_shape = x.shape
        batch_dims = original_shape[:-1]

        M = int(np.prod(batch_dims))
        x_2d = x.reshape(M, self.in_features).to(torch.float32)

        if self.weight.device != x.device:
            self.weight = self.weight.to(x.device)
        output = x_2d @ self.weight.t()

        if self.has_bias and self.bias_param is not None:
            if self.bias_param.device != x.device:
                self.bias_param = self.bias_param.to(x.device)
            output = output + self.bias_param

        return output.reshape(*batch_dims, self.out_features)


class Embedding:
    """Embedding layer using CUDA kernel."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.zeros((num_embeddings, embedding_dim), dtype=torch.float32)

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        original_shape = input_ids.shape

        if self.weight.device != input_ids.device:
            self.weight = self.weight.to(input_ids.device)

        if not input_ids.is_cuda:
            flat = input_ids.reshape(-1).to(torch.int64)
            output = self.weight.index_select(0, flat)
            return output.reshape(*original_shape, self.embedding_dim)

        m = _get_cuda_module()
        output = m.embedding_cuda(input_ids, self.weight)
        batch_size = int(np.prod(original_shape))
        return output.reshape(*original_shape, self.embedding_dim)


def softmax(x: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """Softmax using CUDA kernel."""
    if axis != -1 and axis != len(x.shape) - 1:
        x = torch.movedim(x, axis, -1)

    original_shape = x.shape

    if x.is_cuda:
        x_f32 = x.to(torch.float32).contiguous()
        m = _get_cuda_module()
        result = m.softmax_cuda(x_f32)
        result = result.reshape(original_shape)
    else:
        result = torch.softmax(x, dim=-1)

    if axis != -1 and axis != len(original_shape) - 1:
        result = torch.movedim(result, -1, axis)

    return result


class MLP:
    """MLP with SwiGLU gating."""

    FUSED = False
    TILE_M, TILE_N, TILE_K = 64, 64, 32

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        activation: str = "silu",
        bias: bool = False,
        use_gating: bool = True,
    ):
        self.use_gating = use_gating
        self.act_fn = get_activation(activation)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.bias_enabled = bias

        if use_gating:
            self.gate_proj = Linear(hidden_size, intermediate_size, bias=bias)
            self.up_proj = Linear(hidden_size, intermediate_size, bias=bias)
        else:
            self.up_proj = Linear(hidden_size, intermediate_size, bias=bias)

        self.down_proj = Linear(intermediate_size, hidden_size, bias=bias)

        self._gate_weight_t = None
        self._up_weight_t = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_standard(x)

    def _forward_standard(self, x: torch.Tensor) -> torch.Tensor:
        """Standard (unfused) forward pass."""
        if self.use_gating:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(self.act_fn(self.up_proj(x)))


class EncoderMLP:
    """Encoder MLP (no gating)."""

    FUSED = False
    TILE_M, TILE_N, TILE_K = 64, 64, 32

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        activation: str = "gelu",
        bias: bool = True,
    ):
        self.fc1 = Linear(hidden_size, intermediate_size, bias=bias)
        self.fc2 = Linear(intermediate_size, hidden_size, bias=bias)
        self.act_fn = get_activation(activation)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.bias_enabled = bias
        self.activation = activation

        self._fc1_weight_t = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_standard(x)

    def _forward_standard(self, x: torch.Tensor) -> torch.Tensor:
        """Standard (unfused) forward pass."""
        return self.fc2(self.act_fn(self.fc1(x)))


if __name__ == "__main__":
    print("Testing CUDA Layers...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n=== RMSNorm ===")
    norm = RMSNorm(256)
    x = torch.randn(2, 16, 256, device=device, dtype=torch.float32)
    y = norm(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")

    # Verify against torch
    x_float = x.to(torch.float32)
    variance = torch.mean(x_float * x_float, dim=-1, keepdim=True)
    ref = x_float * torch.rsqrt(variance + 1e-6)
    print(f"Max error vs torch: {(y - ref).abs().max().item():.6e}")

    print("\n=== LayerNorm ===")
    ln = LayerNorm(256)
    y = ln(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")

    ref_ln = torch.nn.functional.layer_norm(x, [256])
    print(f"Max error vs torch: {(y - ref_ln).abs().max().item():.6e}")

    print("\n=== GELU ===")
    y = gelu(x)
    ref_gelu = torch.nn.functional.gelu(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    print(f"Max error vs torch: {(y - ref_gelu).abs().max().item():.6e}")

    print("\n=== SiLU ===")
    y = silu(x)
    ref_silu = torch.nn.functional.silu(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    print(f"Max error vs torch: {(y - ref_silu).abs().max().item():.6e}")

    print("\n=== Linear ===")
    linear = Linear(256, 512)
    y = linear(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")

    print("\n=== Embedding ===")
    emb = Embedding(1000, 256)
    ids = torch.randint(0, 1000, (2, 16), device=device, dtype=torch.int32)
    y = emb(ids)
    print(f"Input: {ids.shape} -> Output: {y.shape}")

    print("\n=== Softmax ===")
    x_sm = torch.randn(2, 4, 16, 16, device=device, dtype=torch.float32)
    y = softmax(x_sm, axis=-1)
    print(f"Input: {x_sm.shape} -> Output: {y.shape}")
    print(f"Sum along last axis: {float(y[0, 0, 0].sum()):.6f} (should be 1.0)")

    print("\n=== MLP ===")
    mlp = MLP(256, 512, activation="silu", use_gating=True)
    y = mlp(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")

    print("\nAll CUDA layers working!")
