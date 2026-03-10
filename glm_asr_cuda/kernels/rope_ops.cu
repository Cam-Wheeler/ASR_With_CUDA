#include <torch/extension.h>

// Kernel declaration (defined in rope_kernels.cu)
__global__ void compute_freqs_kernel(
    const float* __restrict__ positions,
    const float* __restrict__ inv_freq,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int half_dim,
    int rotary_dim);

// ---- RoPE frequency computation wrapper ----
void compute_freqs_cuda(torch::Tensor positions, torch::Tensor inv_freq,
                        torch::Tensor cos_out, torch::Tensor sin_out,
                        int seq_len, int half_dim, int rotary_dim) {
    int threads = half_dim;
    if (threads > 1024) threads = 1024;
    compute_freqs_kernel<<<seq_len, threads>>>(
        positions.data_ptr<float>(), inv_freq.data_ptr<float>(),
        cos_out.data_ptr<float>(), sin_out.data_ptr<float>(),
        half_dim, rotary_dim);
}

// ---- pybind11 module ----
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_freqs_cuda", &compute_freqs_cuda, "Compute RoPE frequencies (CUDA)");
}
