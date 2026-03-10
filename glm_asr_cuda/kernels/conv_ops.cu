#include <torch/extension.h>

// Kernel declaration (defined in conv_kernels.cu)
__global__ void conv1d_matmul_kernel(
    const float* __restrict__ col,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int out_channels,
    int col_size,
    int out_length,
    int stride_col0, int stride_col1, int stride_col2,
    int stride_w0, int stride_w1,
    int stride_out0, int stride_out1, int stride_out2);

// ---- Conv1d matmul wrapper ----
torch::Tensor conv1d_matmul_cuda(
    torch::Tensor col, torch::Tensor weight, torch::Tensor output,
    int out_channels, int col_size, int out_length)
{
    int batch = col.size(0);
    int total_elements = out_channels * out_length;
    int threads = 256;
    if (threads > total_elements) threads = total_elements;

    conv1d_matmul_kernel<<<batch, threads>>>(
        col.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        out_channels, col_size, out_length,
        col.stride(0), col.stride(1), col.stride(2),
        weight.stride(0), weight.stride(1),
        output.stride(0), output.stride(1), output.stride(2));

    return output;
}

// ---- pybind11 module ----
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("conv1d_matmul_cuda", &conv1d_matmul_cuda, "Conv1d matmul (CUDA)");
}
