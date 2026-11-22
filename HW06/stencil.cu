#include "stencil.cuh"
#include <cuda_runtime.h>

__global__ void stencil_kernel(const float* image, const float* mask, float* output, unsigned int n, unsigned int R) {
    extern __shared__ float s_mem[];

    unsigned int mask_len = 2 * R + 1;
    unsigned int tile_len = blockDim.x + 2 * R;

    float* s_mask = s_mem;
    float* s_image = s_mask + mask_len;
    float* s_output = s_image + tile_len;

    unsigned int tid = threadIdx.x;
    long long block_start = static_cast<long long>(blockIdx.x) * blockDim.x;
    long long g_idx = block_start + tid;

    // Load mask into shared memory
    for (unsigned int i = tid; i < mask_len; i += blockDim.x) {
        s_mask[i] = mask[i];
    }

    // Load image tile plus left/right halos into shared memory
    for (unsigned int i = tid; i < tile_len; i += blockDim.x) {
        long long img_idx = block_start + static_cast<long long>(i) - static_cast<long long>(R);
        if (img_idx < 0 || img_idx >= static_cast<long long>(n)) {
            s_image[i] = 1.0f;
        } else {
            s_image[i] = image[img_idx];
        }
    }

    __syncthreads();

    // Compute 1D convolution for valid output elements
    if (g_idx < static_cast<long long>(n)) {
        float sum = 0.0f;
        for (unsigned int j = 0; j < mask_len; ++j) {
            sum += s_image[tid + j] * s_mask[j];
        }
        s_output[tid] = sum;
        output[g_idx] = s_output[tid];
    }
}

void stencil(const float* image,
             const float* mask,
             float* output,
             unsigned int n,
             unsigned int R,
             unsigned int threads_per_block) {
    unsigned int blocks = (n + threads_per_block - 1) / threads_per_block;
    size_t shared_bytes = (2 * R + 1 + threads_per_block + 2 * R + threads_per_block) * sizeof(float);

    stencil_kernel<<<blocks, threads_per_block, shared_bytes>>>(image, mask, output, n, R);
    cudaDeviceSynchronize();
}


