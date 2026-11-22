#include "stencil.cuh"
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::cerr << "Usage: ./task2 n R threads_per_block\n";
        return 1;
    }

    unsigned int n = static_cast<unsigned int>(std::stoul(argv[1]));
    unsigned int R = static_cast<unsigned int>(std::stoul(argv[2]));
    unsigned int threads_per_block = static_cast<unsigned int>(std::stoul(argv[3]));

    size_t mask_len = 2ULL * R + 1ULL;
    size_t img_bytes = static_cast<size_t>(n) * sizeof(float);
    size_t mask_bytes = mask_len * sizeof(float);

    std::vector<float> h_image(n);
    std::vector<float> h_output(n, 0.0f);
    std::vector<float> h_mask(mask_len);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (unsigned int i = 0; i < n; ++i) {
        h_image[i] = dist(rng);
    }
    for (size_t i = 0; i < mask_len; ++i) {
        h_mask[i] = dist(rng);
    }

    float *d_image = nullptr, *d_mask = nullptr, *d_output = nullptr;
    cudaMalloc(&d_image, img_bytes);
    cudaMalloc(&d_mask, mask_bytes);
    cudaMalloc(&d_output, img_bytes);

    cudaMemcpy(d_image, h_image.data(), img_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, h_mask.data(), mask_bytes, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    stencil(d_image, d_mask, d_output, n, R, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaMemcpy(h_output.data(), d_output, img_bytes, cudaMemcpyDeviceToHost);

    std::cout << h_output[n - 1] << "\n";
    std::cout << elapsed_ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_image);
    cudaFree(d_mask);
    cudaFree(d_output);

    return 0;
}

