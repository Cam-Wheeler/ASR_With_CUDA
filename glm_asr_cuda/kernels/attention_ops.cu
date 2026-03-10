#include <torch/extension.h>

#define TILE_Q 16
#define TILE_K 16
#define TILE_D 16

// Kernel declarations (defined in attention_kernels.cu)
__global__ void attention_scores_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    float* __restrict__ scores,
    float scale,
    int seq_q, int seq_k, int head_dim,
    int stride_q0, int stride_q1, int stride_q2,
    int stride_k0, int stride_k1, int stride_k2,
    int stride_s0, int stride_s1, int stride_s2,
    int tile_q, int tile_k, int tile_d);

__global__ void softmax_inplace_kernel(
    float* __restrict__ scores,
    int n_cols);

__global__ void attention_output_kernel(
    const float* __restrict__ weights,
    const float* __restrict__ v,
    float* __restrict__ output,
    int seq_k, int head_dim,
    int stride_w0, int stride_w1, int stride_w2,
    int stride_v0, int stride_v1, int stride_v2,
    int stride_o0, int stride_o1, int stride_o2);

// ---- Attention scores wrapper ----
torch::Tensor attention_scores_cuda(
    torch::Tensor q, torch::Tensor k, float scale,
    int seq_q, int seq_k, int head_dim)
{
    int BH = q.size(0);
    auto scores = torch::empty({BH, seq_q, seq_k}, q.options());
    dim3 grid(BH, (seq_q + TILE_Q - 1) / TILE_Q, (seq_k + TILE_K - 1) / TILE_K);
    dim3 block(TILE_Q, TILE_K);
    int smem = (TILE_Q + TILE_K) * TILE_D * sizeof(float);

    attention_scores_kernel<<<grid, block, smem>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), scores.data_ptr<float>(),
        scale, seq_q, seq_k, head_dim,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        scores.stride(0), scores.stride(1), scores.stride(2),
        TILE_Q, TILE_K, TILE_D);

    return scores;
}

// ---- Softmax in-place wrapper ----
void softmax_inplace_cuda(torch::Tensor scores, int n_cols) {
    int n_rows = scores.numel() / n_cols;
    int threads = 256;
    if (threads > n_cols) {
        int t = 1;
        while (t < n_cols) t <<= 1;
        threads = t;
    }
    if (threads > 1024) threads = 1024;
    int smem = threads * sizeof(float);
    softmax_inplace_kernel<<<n_rows, threads, smem>>>(
        scores.data_ptr<float>(), n_cols);
}

// ---- Attention output wrapper ----
torch::Tensor attention_output_cuda(
    torch::Tensor weights, torch::Tensor v,
    int seq_q, int seq_k, int head_dim)
{
    int BH = weights.size(0);
    auto output = torch::empty({BH, seq_q, head_dim}, v.options());

    int threads = head_dim;
    if (threads > 1024) threads = 1024;
    dim3 grid(BH, seq_q);

    attention_output_kernel<<<grid, threads>>>(
        weights.data_ptr<float>(), v.data_ptr<float>(), output.data_ptr<float>(),
        seq_k, head_dim,
        weights.stride(0), weights.stride(1), weights.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        output.stride(0), output.stride(1), output.stride(2));

    return output;
}

// ---- pybind11 module ----
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attention_scores_cuda", &attention_scores_cuda, "Attention scores (CUDA)");
    m.def("softmax_inplace_cuda", &softmax_inplace_cuda, "Softmax in-place (CUDA)");
    m.def("attention_output_cuda", &attention_output_cuda, "Attention output (CUDA)");
}
