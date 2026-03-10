#include <torch/extension.h>

// Kernel declarations (defined in layers_kernels.cu)
__global__ void silu_kernel(const float* __restrict__ x,
                            float* __restrict__ y, int n);
__global__ void gelu_kernel(const float* __restrict__ x,
                            float* __restrict__ y, int n);
__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               float* __restrict__ y,
                               int hidden_size, float eps);
__global__ void layernorm_kernel(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 const float* __restrict__ b,
                                 float* __restrict__ y,
                                 int hidden_size, float eps);
__global__ void softmax_kernel(const float* __restrict__ x,
                               float* __restrict__ y, int n_cols);
__global__ void embedding_kernel(const int* __restrict__ indices,
                                 const float* __restrict__ weight,
                                 float* __restrict__ output,
                                 int embedding_dim, int stride_w0);

// ---- SiLU wrapper ----
torch::Tensor silu_cuda(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    silu_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}

// ---- GELU wrapper ----
torch::Tensor gelu_cuda(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    gelu_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}

// ---- RMSNorm wrapper ----
torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor w, float eps) {
    auto sizes = x.sizes();
    int hidden_size = sizes[sizes.size() - 1];
    int batch = x.numel() / hidden_size;
    auto x_flat = x.reshape({batch, hidden_size}).contiguous();
    auto out = torch::empty_like(x_flat);

    int threads = 256;
    if (threads > hidden_size) threads = hidden_size;
    // Round up to next power of two for reduction
    int t = 1;
    while (t < threads) t <<= 1;
    threads = t;
    if (threads > 1024) threads = 1024;

    int smem = threads * sizeof(float);
    rmsnorm_kernel<<<batch, threads, smem>>>(
        x_flat.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
        hidden_size, eps);
    return out.reshape(sizes);
}

// ---- LayerNorm wrapper ----
torch::Tensor layernorm_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, float eps) {
    auto sizes = x.sizes();
    int hidden_size = sizes[sizes.size() - 1];
    int batch = x.numel() / hidden_size;
    auto x_flat = x.reshape({batch, hidden_size}).contiguous();
    auto out = torch::empty_like(x_flat);

    int threads = 256;
    if (threads > hidden_size) threads = hidden_size;
    int t = 1;
    while (t < threads) t <<= 1;
    threads = t;
    if (threads > 1024) threads = 1024;

    int smem = threads * sizeof(float);
    layernorm_kernel<<<batch, threads, smem>>>(
        x_flat.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(),
        out.data_ptr<float>(), hidden_size, eps);
    return out.reshape(sizes);
}

// ---- Softmax wrapper ----
torch::Tensor softmax_cuda(torch::Tensor x) {
    auto sizes = x.sizes();
    int n_cols = sizes[sizes.size() - 1];
    int batch = x.numel() / n_cols;
    auto x_flat = x.reshape({batch, n_cols}).contiguous();
    auto out = torch::empty_like(x_flat);

    int threads = 256;
    if (threads > n_cols) {
        int t = 1;
        while (t < n_cols) t <<= 1;
        threads = t;
    }
    if (threads > 1024) threads = 1024;

    int smem = threads * sizeof(float);
    softmax_kernel<<<batch, threads, smem>>>(
        x_flat.data_ptr<float>(), out.data_ptr<float>(), n_cols);
    return out.reshape(sizes);
}

// ---- Embedding wrapper ----
torch::Tensor embedding_cuda(torch::Tensor indices, torch::Tensor weight) {
    auto idx_flat = indices.reshape({-1}).to(torch::kInt32).contiguous();
    int batch = idx_flat.numel();
    int embedding_dim = weight.size(1);
    auto out = torch::empty({batch, embedding_dim}, weight.options());

    int threads = 256;
    dim3 grid(batch, (embedding_dim + threads - 1) / threads);
    embedding_kernel<<<grid, threads>>>(
        idx_flat.data_ptr<int>(), weight.data_ptr<float>(), out.data_ptr<float>(),
        embedding_dim, weight.stride(0));
    return out;
}

// ---- pybind11 module ----
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("silu_cuda", &silu_cuda, "SiLU activation (CUDA)");
    m.def("gelu_cuda", &gelu_cuda, "GELU activation (CUDA)");
    m.def("rmsnorm_cuda", &rmsnorm_cuda, "RMSNorm (CUDA)");
    m.def("layernorm_cuda", &layernorm_cuda, "LayerNorm (CUDA)");
    m.def("softmax_cuda", &softmax_cuda, "Softmax (CUDA)");
    m.def("embedding_cuda", &embedding_cuda, "Embedding lookup (CUDA)");
}
