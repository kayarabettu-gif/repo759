#include "cuda_check.cuh"
#include "matmul.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

template <typename T>
T entry(std::size_t index, std::uint32_t seed) {
    std::uint32_t bits = static_cast<std::uint32_t>(index) ^ seed;
    bits ^= bits >> 16;
    bits *= 0x7feb352dU;
    bits ^= bits >> 15;
    bits *= 0x846ca68bU;
    bits ^= bits >> 16;
    const int value = int(bits % 17) - 8;
    if constexpr (std::is_integral_v<T>) {
        return value;
    } else {
        return static_cast<T>(value) / 8;
    }
}

constexpr std::uint32_t seed_a = 0x19643bc7U;
constexpr std::uint32_t seed_b = 0xf55c21e3U;

template <typename T>
void copy_matrix(T* device, std::size_t count, std::uint32_t seed, std::vector<T>& host) {
    for (std::size_t offset = 0; offset < count; offset += host.size()) {
        const std::size_t length = std::min(host.size(), count - offset);
        for (std::size_t i = 0; i < length; ++i) {
            host[i] = entry<T>(offset + i, seed);
        }
        CUDA_CHECK(cudaMemcpy(device + offset, host.data(), length * sizeof(T), cudaMemcpyHostToDevice));
    }
}

template <typename T>
void check_element(T result, std::size_t n, std::size_t row, std::size_t col) {
    T reference = 0;
    for (std::size_t k = 0; k < n; ++k) {
        reference += entry<T>(row * n + k, seed_a) * entry<T>(k * n + col, seed_b);
    }
    if (result != reference) {
        throw std::runtime_error("matrix mismatch at (" + std::to_string(row) + ", " +
                                 std::to_string(col) + "): got " + std::to_string(result) +
                                 ", expected " + std::to_string(reference));
    }
}

template <typename T>
void run(std::size_t n, unsigned int block_dim, const char* type,
         void (*multiply)(const T*, const T*, T*, std::size_t, unsigned int)) {
    const std::size_t count = n * n;
    std::cerr << "task1 " << type << " n=" << n << " block_dim=" << block_dim << '\n';
    DeviceBuffer<T> A(count), B(count);
    std::size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    std::size_t band_rows = n;
    constexpr std::size_t headroom = 64u << 20;
    if (count * sizeof(T) + headroom > free_bytes) {
        const std::size_t available = free_bytes > headroom ? free_bytes - headroom : free_bytes;
        const std::size_t budget = std::min<std::size_t>(available, 512u << 20);
        band_rows = (budget / (n * sizeof(T)) / block_dim) * block_dim;
        if (band_rows == 0) {
            throw std::runtime_error("insufficient GPU memory for a tile row of C");
        }
        std::cerr << "C uses a reusable buffer of " << band_rows << " rows\n";
    }
    DeviceBuffer<T> C(band_rows * n);
    std::vector<T> host(std::min<std::size_t>(count, 1u << 20));
    copy_matrix(A.data(), count, seed_a, host);
    copy_matrix(B.data(), count, seed_b, host);
    CUDA_CHECK(cudaMemset(C.data(), 0, band_rows * n * sizeof(T)));

    const std::size_t edge = std::min<std::size_t>(n - 1, block_dim);
    constexpr std::size_t sample_count = 6;
    const std::array<std::pair<std::size_t, std::size_t>, sample_count> samples{{
        {0, 0}, {n - 1, n - 1}, {n / 2, n / 2}, {edge, edge == 0 ? 0 : edge - 1},
        {0, n - 1}, {n - 1, 0}
    }};
    std::array<T, sample_count> sample_values{};
    double ms = 0;
    CudaEvent start, stop;
    for (std::size_t first_row = 0; first_row < n; first_row += band_rows) {
        const std::size_t rows = std::min(n - first_row, band_rows);
        start.record();
        if (band_rows == n) {
            multiply(A.data(), B.data(), C.data(), n, block_dim);
        } else {
            matmul_rows(A.data(), B.data(), C.data(), n, block_dim, first_row, rows);
        }
        stop.record();
        ms += stop.milliseconds_since(start);

        if (n <= 128) {
            CUDA_CHECK(cudaMemcpy(host.data() + first_row * n, C.data(), rows * n * sizeof(T),
                                  cudaMemcpyDeviceToHost));
        } else {
            for (std::size_t i = 0; i < samples.size(); ++i) {
                const auto [row, col] = samples[i];
                if (row >= first_row && row < first_row + rows) {
                    const std::size_t offset = (row - first_row) * n + col;
                    CUDA_CHECK(cudaMemcpy(&sample_values[i], C.data() + offset, sizeof(T),
                                          cudaMemcpyDeviceToHost));
                }
            }
        }
    }

    T first = 0;
    T last = 0;
    if (n <= 128) {
        for (std::size_t i = 0; i < count; ++i) {
            check_element(host[i], n, i / n, i % n);
        }
        first = host.front();
        last = host.back();
        std::cerr << "CPU reference passed for all " << count << " elements\n";
    } else {
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const auto [row, col] = samples[i];
            check_element(sample_values[i], n, row, col);
        }
        first = sample_values[0];
        last = sample_values[1];
        std::cerr << "CPU reference passed for " << samples.size() << " sampled elements\n";
    }

    std::cout << std::setprecision(std::max(std::numeric_limits<T>::max_digits10, 9))
              << first << '\n' << last << '\n' << ms << '\n';
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: task1 n block_dim\n";
        return 1;
    }
    try {
        const unsigned int n = positive_arg(argv[1], 1u << 14, "n");
        const unsigned int block_dim = positive_arg(argv[2], 32, "block_dim");
        run(n, block_dim, "int", matmul_1);
        run(n, block_dim, "float", matmul_2);
        run(n, block_dim, "double", matmul_3);
    } catch (const std::exception& error) {
        std::cerr << "task1: " << error.what() << '\n';
        return 1;
    }
}
