#include "cuda_check.cuh"
#include "reduce.cuh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: task2 N threads_per_block\n";
        return 1;
    }
    try {
        const unsigned int n = positive_arg(argv[1], 1u << 30, "N");
        const unsigned int threads = positive_arg(argv[2], 1024, "threads_per_block");
        const unsigned int blocks = 1 + (n - 1) / (2 * threads);
        std::cerr << "task2 N=" << n << " threads_per_block=" << threads
                  << " first_pass_blocks=" << blocks << '\n';
        DeviceBuffer<float> device_input(n), device_output(blocks);
        std::vector<float> host(std::min(n, 1u << 20));
        std::mt19937 engine(759);
        std::uniform_real_distribution<float> random(-1.0f, 1.0f);
        double reference = 0;
        for (std::size_t offset = 0; offset < n; offset += host.size()) {
            const std::size_t count = std::min(host.size(), n - offset);
            for (std::size_t i = 0; i < count; ++i) {
                host[i] = random(engine);
                reference += host[i];
            }
            CUDA_CHECK(cudaMemcpy(device_input.data() + offset, host.data(), count * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }

        float* input = device_input.data();
        float* output = device_output.data();
        CudaEvent start, stop;
        start.record();
        reduce(&input, &output, n, threads);
        stop.record();
        const float ms = stop.milliseconds_since(start);

        float result = 0;
        CUDA_CHECK(cudaMemcpy(&result, output, sizeof(result), cudaMemcpyDeviceToHost));
        const double error = std::abs(result - reference);
        const double tolerance = 2e-6 * std::sqrt(double(n));
        std::cerr << std::setprecision(12) << "CPU reference=" << reference
                  << " absolute_error=" << error << " tolerance=" << tolerance << '\n';
        if (!(error <= tolerance)) {
            throw std::runtime_error("GPU sum differs from the CPU reference");
        }
        std::cerr << "CPU reference passed\n";
        std::cout << std::setprecision(9) << result << '\n' << ms << '\n';
    } catch (const std::exception& error) {
        std::cerr << "task2: " << error.what() << '\n';
        return 1;
    }
}
