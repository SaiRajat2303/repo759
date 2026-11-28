#include "stencil.cuh"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char* argv[])
{
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " n R threads_per_block\n";
        return 1;
    }

    const long parsed_n = std::atol(argv[1]);
    const long parsed_R = std::atol(argv[2]);
    const long parsed_threads = std::atol(argv[3]);

    if (parsed_n <= 0 ||
        parsed_R < 0 ||
        parsed_threads < 32 ||
        parsed_threads > 1024 ||
        parsed_threads % 32 != 0) {
        std::cerr << "Invalid n, R, or threads_per_block.\n";
        return 1;
    }

    const unsigned int n = static_cast<unsigned int>(parsed_n);
    const unsigned int R = static_cast<unsigned int>(parsed_R);
    const unsigned int threads_per_block = static_cast<unsigned int>(parsed_threads);

    const std::size_t image_size = n;
    const std::size_t mask_size = 2 * static_cast<std::size_t>(R) + 1;

    // Generate the input data on the CPU.
    std::vector<float> host_image(image_size);
    std::vector<float> host_mask(mask_size);

    std::random_device entropy_source;
    std::mt19937_64 generator(entropy_source());
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    for (float& value : host_image) {
        value = distribution(generator);
    }

    for (float& value : host_mask) {
        value = distribution(generator);
    }

    // Allocate arrays in GPU device memory.
    float* device_image;
    float* device_mask;
    float* device_output;

    cudaMalloc(
        reinterpret_cast<void**>(&device_image),
        image_size * sizeof(float));
    cudaMalloc(
        reinterpret_cast<void**>(&device_mask),
        mask_size * sizeof(float));
    cudaMalloc(
        reinterpret_cast<void**>(&device_output),
        image_size * sizeof(float));

    // Copy the input arrays from the CPU to the GPU.
    cudaMemcpy(
        device_image,
        host_image.data(),
        image_size * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(
        device_mask,
        host_mask.data(),
        mask_size * sizeof(float),
        cudaMemcpyHostToDevice);

    // Time the stencil call using CUDA events.
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    stencil(
        device_image,
        device_mask,
        device_output,
        n,
        R,
        threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    // Copy the final output element back to the CPU for printing.
    float last_element;
    cudaMemcpy(
        &last_element,
        device_output + image_size - 1,
        sizeof(float),
        cudaMemcpyDeviceToHost);

    std::cout << last_element << '\n';
    std::cout << elapsed_ms << '\n';

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(device_image);
    cudaFree(device_mask);
    cudaFree(device_output);

    return 0;
}