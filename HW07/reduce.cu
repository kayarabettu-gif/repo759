#ifndef __CUDACC_RTC__
#include "reduce.cuh"
#include "cuda_check.cuh"

#include <utility>
#endif

__global__ void reduce_kernel(float* input, float* output, unsigned int n) {
    extern __shared__ float sums[];
    const unsigned int tid = threadIdx.x;
    const unsigned int first = 2 * blockIdx.x * blockDim.x + tid;
    const unsigned int second = first + blockDim.x;

    float sum = first < n ? input[first] : 0.0f;
    if (second < n) {
        sum += input[second];
    }
    sums[tid] = sum;
    __syncthreads();

    for (unsigned int active = blockDim.x; active > 1;) {
        const unsigned int next = (active + 1) / 2;
        if (tid < active - next) {
            sums[tid] += sums[tid + next];
        }
        __syncthreads();
        active = next;
    }

    if (tid == 0) {
        output[blockIdx.x] = sums[0];
    }
}

#ifndef __CUDACC_RTC__
void reduce(float** input, float** output, unsigned int n, unsigned int threads_per_block) {
    if (n == 0 || n > (1u << 30) || threads_per_block == 0 || threads_per_block > 1024) {
        throw std::invalid_argument("invalid reduction length or block size");
    }

    float* src = *input;
    float* dst = *output;
    const unsigned int elements_per_block = 2 * threads_per_block;
    for (;;) {
        const unsigned int blocks = 1 + (n - 1) / elements_per_block;
        reduce_kernel<<<blocks, threads_per_block, threads_per_block * sizeof(float)>>>(src, dst, n);
        CUDA_CHECK(cudaGetLastError());
        if (blocks == 1) {
            *input = src;
            *output = dst;
            return;
        }
        n = blocks;
        std::swap(src, dst);
    }
}
#endif
