#ifndef STENCIL_CUH
#define STENCIL_CUH

__global__ void stencil_kernel(const float* image, const float* mask, float* output, unsigned int n, unsigned int R);

void stencil(const float* image,
             const float* mask,
             float* output,
             unsigned int n,
             unsigned int R,
             unsigned int threads_per_block);

#endif


