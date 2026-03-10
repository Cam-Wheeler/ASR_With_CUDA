#include <cuda_runtime.h>
#include <math.h>

// ============================================================
// Computes scaled attention score between Q and K. 
// ============================================================
__global__ void attention_scores_kernel(
    const float* __restrict__ q,     // (BH, seq_q, head_dim)
    const float* __restrict__ k,     // (BH, seq_k, head_dim)
    float* __restrict__ scores,      // (BH, seq_q, seq_k)
    float scale,
    int seq_q, int seq_k, int head_dim,
    int stride_q0, int stride_q1, int stride_q2,
    int stride_k0, int stride_k1, int stride_k2,
    int stride_s0, int stride_s1, int stride_s2,
    int tile_q, int tile_k, int tile_d)
{
    extern __shared__ float smem[];
    float* q_tile = smem;
    float* k_tile = smem + tile_q * tile_d;

    int head_idx = blockIdx.x;
    int q_idx = blockIdx.y;
    int k_idx = blockIdx.z;

    int thread_x = threadIdx.x;
    int thread_y = threadIdx.y;
    
    int global_mem_q = q_idx * tile_q + thread_x;
    int global_mem_k = k_idx * tile_k + thread_y;
    
    float acc = 0.0f;

    // Loop through the tiles across the matrices.
    for (int i = 0; i < head_dim; i += tile_d) {
        
        // Load Q into shared memory. 
        if (global_mem_q < seq_q && (thread_y + i) < head_dim) {
            q_tile[thread_x * tile_d + thread_y] = q[head_idx * stride_q0 + (q_idx * tile_q + thread_x) * stride_q1 + (thread_y + i) * stride_q2];
        } else {
            q_tile[thread_x * tile_d + thread_y] = 0.0f;
        }

        // Load K into shared memory.
        if (global_mem_k < seq_k && (thread_x + i) < head_dim) {    
            k_tile[thread_y * tile_d + thread_x] = k[head_idx * stride_k0 + (k_idx * tile_k + thread_y) * stride_k1 + (thread_x + i) * stride_k2];
        } else {
            k_tile[thread_y * tile_d + thread_x] = 0.0f;
        }
        __syncthreads();

        // Compute partial dot, add to register.
        for (int j = 0; j < tile_d; j++) {
            acc += q_tile[thread_x * tile_d + j] * k_tile[thread_y * tile_d + j];
        }
        __syncthreads();
    }

    // Write to out.
    if (global_mem_q < seq_q && global_mem_k < seq_k) {
        scores[head_idx * stride_s0 + (q_idx * tile_q + thread_x) * stride_s1 + (k_idx * tile_k + thread_y) * stride_s2] = acc * scale;
    }
}


// ============================================================
// In-place softmax over each row in the scores matrix. 
// ============================================================
__global__ void softmax_inplace_kernel(
    float* __restrict__ scores,     // (BH, seq_q, seq_k)
    int n_cols)
{
    int block_idx = blockIdx.x;
    int block_dim = blockDim.x;
    int thread_idx = threadIdx.x;
    extern __shared__ float smem[];

    // Get the max of the scores so we are numerically stable.
    float local_max = -1e30f;
    for (int i = thread_idx; i < n_cols; i += block_dim) {
        local_max = fmaxf(scores[block_idx * n_cols + i], local_max);
    }
    smem[thread_idx] = local_max;
    __syncthreads();

    // Now we reduce the max scores to get the biggest one. 
    for (int s = block_dim / 2; s > 0; s >>= 1) {
        if (thread_idx < s) {
            smem[thread_idx] = fmaxf(smem[thread_idx], smem[thread_idx + s]);
        }
        __syncthreads();
    }
    float row_max = smem[0];
    __syncthreads();

    // Now we compute the sum of exponentials
    float thread_sum = 0.0f;
    for (int i = thread_idx; i < n_cols; i += block_dim) {
        float exp = expf(scores[block_idx * n_cols + i] - row_max);
        thread_sum += exp;
    }
    smem[thread_idx] = thread_sum;
    __syncthreads();

    // Reduce to get the sum.
    for (int s = block_dim / 2; s > 0; s >>= 1) {
        if (thread_idx < s) {
            smem[thread_idx] += smem[thread_idx + s];
        }
        __syncthreads();
    }
    float denominator = smem[0];

    // So we have the mean expf, lets softmax in place. 
    for (int i = thread_idx; i < n_cols; i += block_dim) {
        scores[block_idx * n_cols + i] = expf(scores[block_idx * n_cols + i] - row_max) / denominator; 
    }
}

// ============================================================
// Computes attention output (weighted sum over values).
// ============================================================
__global__ void attention_output_kernel(
    const float* __restrict__ weights,  // (BH, seq_q, seq_k)
    const float* __restrict__ v,        // (BH, seq_k, head_dim)
    float* __restrict__ output,         // (BH, seq_q, head_dim)
    int seq_k, int head_dim,
    int stride_w0, int stride_w1, int stride_w2,
    int stride_v0, int stride_v1, int stride_v2,
    int stride_o0, int stride_o1, int stride_o2)
{

    int head_id = blockIdx.x;
    int w_id = blockIdx.y;
    int v_id = threadIdx.x;

    float dot = 0.0f;
    if (v_id < head_dim) {
        const float* w_row = weights + head_id * stride_w0 + w_id * stride_w1;
        const float* v_row = v + head_id * stride_v0; // Takes us to the correct head.
        for (int i = 0; i < seq_k; i++) {
            dot += w_row[i * stride_w2] * v_row[i * stride_v1 + v_id * stride_v2]; // Iterates through the "column" of the v matrix. 
        }
        output[head_id * stride_o0 + w_id * stride_o1 + v_id * stride_o2] = dot;
    }
}
