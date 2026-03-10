#include <cuda_runtime.h>
#include <math.h>

// ============================================================
// SiLU activation: y = x * sigmoid(x)
// ============================================================
__global__ void silu_kernel(const float* __restrict__ x,
                            float* __restrict__ y,
                            int n) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        float val = x[index];
        float sigmoid = 1.0f / (1.0f + expf(-val));
        y[index] = val * sigmoid;
    }
}

// ============================================================
// GELU activation (tanh approximation)
//   y = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// ============================================================
__global__ void gelu_kernel(const float* __restrict__ x,
                            float* __restrict__ y,
                            int n) {
    
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        float val = x[index];                                                                                                                                                                                                                                                                                                                                                   
        float x3 = val * val * val;
        float inner = 0.7978845608f * (val + 0.044715f * x3);
        y[index] = val * 0.5f * (1.0f + tanhf(inner));
    }
}

// ============================================================
// RMS Normalisation 
// ============================================================
__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               float* __restrict__ y,
                               int hidden_size,
                               float eps) {
    int block_idx = blockIdx.x;
    int block_dim = blockDim.x;
    int thread_idx = threadIdx.x;
    extern __shared__ float smem[];

    // Get the sum of squares for a row
    float sum = 0.0f;
    for (int i = thread_idx; i < hidden_size; i += block_dim) {
        sum += x[block_idx * hidden_size + i] * x[block_idx * hidden_size + i];
    }
    smem[thread_idx] = sum;
    __syncthreads();

    // Now reduce
    for (int s = block_dim / 2; s > 0; s >>= 1) {
        if (thread_idx < s) {
            smem[thread_idx] += smem[thread_idx + s];
        }
        __syncthreads();
    }

    // Compute RMS
    float rms = rsqrtf(smem[0] / hidden_size + eps);

    // Write to output
    for (int i = thread_idx; i < hidden_size; i += block_dim) {
        y[block_idx * hidden_size + i] = x[block_idx * hidden_size + i] * rms * w[i];
    }
}

// ============================================================
// Layer Normalization
// ============================================================
__global__ void layernorm_kernel(const float* __restrict__ x, // (batch, hidden_size)
                                 const float* __restrict__ w, // (, hidden_size)
                                 const float* __restrict__ b, // (, hidden size)
                                 float* __restrict__ y,
                                 int hidden_size,
                                 float eps) {

    int block_idx = blockIdx.x;
    int block_dim = blockDim.x;
    int thread_idx = threadIdx.x;
    extern __shared__ float smem[];

    // Compute the mean.
    float local_sum = 0.0f;
    for (int i = thread_idx; i < hidden_size; i += block_dim) {
        local_sum += x[block_idx * hidden_size + i];
    }
    smem[thread_idx] = local_sum;
    __syncthreads();
    for (int s = block_dim / 2; s > 0; s >>= 1) {
        if (thread_idx < s) {
            smem[thread_idx] += smem[thread_idx + s];
        }
        __syncthreads();
    }
    float mean = smem[0] / hidden_size;
    __syncthreads();

    // Compute the variance.
    float local_variance = 0.0f;
    for (int i = thread_idx; i < hidden_size; i += block_dim) {
        local_variance += (x[block_idx * hidden_size + i] - mean) * (x[block_idx * hidden_size + i] - mean);
    }
    smem[thread_idx] = local_variance;
    __syncthreads();
    for (int s = block_dim / 2; s > 0; s >>= 1) {
        if (thread_idx < s) {
            smem[thread_idx] += smem[thread_idx + s];
        }
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / hidden_size + eps);

    // Normalise, scale and shift.
    for (int i = thread_idx; i < hidden_size; i += block_dim) {
        y[block_idx * hidden_size + i] = (x[block_idx * hidden_size + i] - mean) * inv_std * w[i] + b[i];
    }
}

// ============================================================
// Numerically stable Softmax.
// ============================================================
__global__ void softmax_kernel(const float* __restrict__ x,
                               float* __restrict__ y,
                               int n_cols) {

    int block_idx = blockIdx.x;
    int block_dim = blockDim.x;
    int thread_idx = threadIdx.x;
    extern __shared__ float smem[];

    // Find the local max.
    float local_max = -1e30f;
    for (int i = thread_idx; i < n_cols; i += block_dim) {
        if (x[block_idx * n_cols + i] > local_max) {
            local_max = x[block_idx * n_cols + i];
        }
    }
    smem[thread_idx] = local_max;
    __syncthreads();

    // Reduce the max.
    for (int s = block_dim / 2; s > 0; s >>= 1) {
        if (thread_idx < s) {
            smem[thread_idx] = fmaxf(smem[thread_idx], smem[thread_idx + s]);
        }
        __syncthreads();
    }

    // We have the max, now we compute the exp
    float row_max = smem[0];
    __syncthreads();
    float thread_sum = 0.0f;
    for (int i = thread_idx; i < n_cols; i += block_dim) {
        float exp = expf(x[block_idx * n_cols + i] - row_max);
        thread_sum += exp;
        y[block_idx * n_cols + i] = exp;
    }
    smem[thread_idx] = thread_sum;
    __syncthreads();

    // Reduction on the exp (sum of them all).
    for (int s = block_dim / 2; s > 0; s >>= 1) {
        if (thread_idx < s) {
            smem[thread_idx] += smem[thread_idx + s];
        }
        __syncthreads();
    }
    float denominator = smem[0];

    // Now norm the output by the denom. 
    for (int i = thread_idx; i < n_cols; i += block_dim) {
        y[block_idx * n_cols + i] = y[block_idx * n_cols + i] / denominator; 
    }
}

// ---- Embedding kernel ----
// Grid: (num_tokens, ceil(embedding_dim/256)), Block: (256,)
__global__ void embedding_kernel(const int* __restrict__ indices,
                                 const float* __restrict__ weight,
                                 float* __restrict__ output,
                                 int embedding_dim,
                                 int stride_w0) {
    int r_idx = blockIdx.x;
    int c_idx = blockIdx.y;
    int thread_idx = threadIdx.x;
    int token_idx = indices[r_idx];
    int offset = c_idx * blockDim.x + thread_idx;
    if (offset < embedding_dim) {
        output[r_idx * embedding_dim + offset] = weight[token_idx * stride_w0 + offset];
    }
}
