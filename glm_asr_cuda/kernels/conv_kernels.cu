#include <cuda_runtime.h>
#include <math.h>

// ============================================================
// Matrix multiplication for im2col convolution.
// ============================================================
__global__ void conv1d_matmul_kernel(
    const float* __restrict__ col,      // (batch, col_size, out_length)
    const float* __restrict__ weight,   // (out_channels, col_size)
    float* __restrict__ output,         // (batch, out_channels, out_length)
    int out_channels,
    int col_size,
    int out_length,
    int stride_col0, int stride_col1, int stride_col2,
    int stride_w0, int stride_w1,
    int stride_out0, int stride_out1, int stride_out2)
{
    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.x;
    int total_output_elements = out_channels * out_length;
    for (int idx = thread_idx; idx < total_output_elements; idx += blockDim.x) {
        int output_channel = idx / out_length;
        int time_position = idx % out_length;
        float accumulation = 0.0f;
        for (int k = 0; k < col_size; k++) {
            accumulation += weight[output_channel * stride_w0 + k * stride_w1] 
                         * col[block_idx * stride_col0 + k * stride_col1 + time_position * stride_col2];
        }
        output[block_idx * stride_out0 + output_channel * stride_out1 + time_position * stride_out2] = accumulation;
    }

}
