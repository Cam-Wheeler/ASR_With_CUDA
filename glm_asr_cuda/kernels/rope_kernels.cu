#include <cuda_runtime.h>
#include <math.h>

// ============================================================
// Compute cos/sin frequencies for Rotary Position Embeddings
// ============================================================
__global__ void compute_freqs_kernel(
    const float* __restrict__ positions,   // (seq_len,)
    const float* __restrict__ inv_freq,    // (half_dim,)
    float* __restrict__ cos_out,           // (seq_len, rotary_dim)
    float* __restrict__ sin_out,           // (seq_len, rotary_dim)
    int half_dim,
    int rotary_dim)
{
    int b_idx = blockIdx.x;
    int t_idx = threadIdx.x;
    if (t_idx < half_dim) {
        float pos = positions[b_idx];
        float i_f = inv_freq[t_idx];
        float inner = pos * i_f;
        float cos_val = cosf(inner);
        float sin_val = sinf(inner);
        cos_out[b_idx * rotary_dim + t_idx] = cos_val;
        cos_out[b_idx * rotary_dim + t_idx + half_dim] = cos_val;
        sin_out[b_idx * rotary_dim + t_idx] = sin_val;
        sin_out[b_idx * rotary_dim + t_idx + half_dim] = sin_val;
    }
}