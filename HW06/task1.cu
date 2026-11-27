// This variant uses cudaMalloc() - allocating into device memory
#include "matmul.cuh"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " n threads_per_block\n";
        return 1;
    }

    const long parsed_n = std::atol(argv[1]);
    const long parsed_t = std::atol(argv[2]);

    if (parsed_n <= 0 ||
        parsed_t < 32 || parsed_t > 1024 || parsed_t % 32 != 0) {
        std::cerr << "Invalid n or threads_per_block.\n";
        return 1;
    }

    const std::size_t n = static_cast<std::size_t>(parsed_n);
    const unsigned int threads_per_block =
        static_cast<unsigned int>(parsed_t);
    const std::size_t count = n * n;
    const std::size_t bytes = count * sizeof(float);

    std::vector<float> host_a(count);
    std::vector<float> host_b(count);

    std::random_device rd;
    std::mt19937_64 generator(rd());
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    for (std::size_t i = 0; i < count; ++i) {
        host_a[i] = distribution(generator);
        host_b[i] = distribution(generator);
    }

    float* device_a;
    float* device_b;
    float* device_c;

    cudaMalloc(reinterpret_cast<void**>(&device_a), bytes);
    cudaMalloc(reinterpret_cast<void**>(&device_b), bytes);
    cudaMalloc(reinterpret_cast<void**>(&device_c), bytes);

    cudaMemcpy(device_a, host_a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(device_b, host_b.data(), bytes, cudaMemcpyHostToDevice);

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul(device_a, device_b, device_c, n, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    float last_element;
    cudaMemcpy(
        &last_element,
        device_c + count - 1,
        sizeof(float),
        cudaMemcpyDeviceToHost);

    std::cout << last_element << '\n';
    std::cout << elapsed_ms << '\n';

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(device_a);
    cudaFree(device_b);
    cudaFree(device_c);

    return 0;
}