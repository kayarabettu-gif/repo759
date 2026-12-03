#ifdef __CUDACC_RTC__
namespace std { using size_t = decltype(sizeof(0)); }
#else
#include "matmul.cuh"
#include "cuda_check.cuh"

#include <algorithm>
#include <cstdint>
#endif

template <typename T>
__global__ void matmul_kernel(const T* A, const T* B, T* C, std::size_t n,
                              unsigned int first_tile_row, std::size_t output_first_row,
                              std::size_t output_end_row) {
    extern __shared__ double shared[];
    const unsigned int width = blockDim.x;
    T* tile_a = reinterpret_cast<T*>(shared);
    T* tile_b = tile_a + width * width;
    const unsigned int x = threadIdx.x;
    const unsigned int y = threadIdx.y;
    const std::size_t row = (blockIdx.y + first_tile_row) * width + y;
    const std::size_t col = blockIdx.x * width + x;
    T sum = 0;

    for (std::size_t tile = 0; tile < n; tile += width) {
        tile_a[y * width + x] = row < n && tile + x < n ? A[row * n + tile + x] : T(0);
        tile_b[y * width + x] = tile + y < n && col < n ? B[(tile + y) * n + col] : T(0);
        __syncthreads();

        for (unsigned int k = 0; k < width; ++k) {
            sum += tile_a[y * width + k] * tile_b[k * width + x];
        }
        __syncthreads();
    }

    if (row < output_end_row && col < n) {
        C[(row - output_first_row) * n + col] = sum;
    }
}

#ifndef __CUDACC_RTC__
template <typename T>
void matmul_rows(const T* A, const T* B, T* C, std::size_t n, unsigned int block_dim,
                 std::size_t first_row, std::size_t row_count) {
    if (n == 0 || n > (1u << 14) || block_dim == 0 || block_dim > 32 ||
        first_row >= n || first_row % block_dim != 0 || row_count == 0 || row_count > n - first_row) {
        throw std::invalid_argument("invalid matrix dimension, tile dimension or output row range");
    }

    const auto tiles = static_cast<unsigned int>((n + block_dim - 1) / block_dim);
    const dim3 block(block_dim, block_dim);
    const std::size_t shared_bytes = 2 * block_dim * block_dim * sizeof(T);

    // Limit each launch to a band of tile rows so large runs fit a desktop GPU's watchdog.
    const std::uint64_t work_per_tile_row = std::uint64_t(tiles) * tiles *
                                             block_dim * block_dim * block_dim;
    const auto rows_per_launch = static_cast<unsigned int>(
        std::max<std::uint64_t>(1, 8'000'000'000ULL / work_per_tile_row));
    const auto first_tile = static_cast<unsigned int>(first_row / block_dim);
    const auto end_tile = first_tile + static_cast<unsigned int>((row_count + block_dim - 1) / block_dim);
    for (unsigned int first = first_tile; first < end_tile;) {
        const unsigned int rows = std::min(end_tile - first, rows_per_launch);
        matmul_kernel<<<dim3(tiles, rows), block, shared_bytes>>>(A, B, C, n, first,
                                                                 first_row, first_row + row_count);
        CUDA_CHECK(cudaGetLastError());
        first += rows;
    }
}

void matmul_1(const int* A, const int* B, int* C, std::size_t n, unsigned int block_dim) {
    matmul_rows(A, B, C, n, block_dim, 0, n);
}

void matmul_2(const float* A, const float* B, float* C, std::size_t n, unsigned int block_dim) {
    matmul_rows(A, B, C, n, block_dim, 0, n);
}

void matmul_3(const double* A, const double* B, double* C, std::size_t n, unsigned int block_dim) {
    matmul_rows(A, B, C, n, block_dim, 0, n);
}

template void matmul_rows<int>(const int*, const int*, int*, std::size_t, unsigned int,
                               std::size_t, std::size_t);
template void matmul_rows<float>(const float*, const float*, float*, std::size_t, unsigned int,
                                 std::size_t, std::size_t);
template void matmul_rows<double>(const double*, const double*, double*, std::size_t, unsigned int,
                                  std::size_t, std::size_t);
#endif
