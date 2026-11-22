#include "matmul.cuh"
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: ./task1 n threads_per_block\n";
        return 1;
    }

    size_t n = std::stoull(argv[1]);
    unsigned int threads_per_block = static_cast<unsigned int>(std::stoul(argv[2]));
    size_t num_elems = n * n;
    size_t bytes = num_elems * sizeof(float);

    // Allocate and initialize host matrices in [-1, 1]
    std::vector<float> h_A(num_elems);
    std::vector<float> h_B(num_elems);
    std::vector<float> h_C(num_elems, 0.0f);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < num_elems; ++i) {
        h_A[i] = dist(rng);
        h_B[i] = dist(rng);
    }

    // Allocate device memory
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice);

    // Time matmul using CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul(d_A, d_B, d_C, n, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);

    // Print last element of C and execution time in ms
    std::cout << h_C[num_elems - 1] << "\n";
    std::cout << elapsed_ms << "\n";

    // Clean up
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}


