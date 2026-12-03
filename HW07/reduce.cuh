#ifndef HW07_REDUCE_CUH
#define HW07_REDUCE_CUH

#include <cuda_runtime.h>

__global__ void reduce_kernel(float* input, float* output, unsigned int n);

// The buffers may swap roles. Read the final sum from (*output)[0].
void reduce(float** input, float** output, unsigned int n, unsigned int threads_per_block);

#endif
