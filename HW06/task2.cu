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

    // A CUDA block can contain at most 1024 threads.
    if (parsed_n <= 0 ||
        parsed_R <= 0 ||
        parsed_threads <= 0 ||
        parsed_threads > 1024 ||
        2 * parsed_R + 1 > parsed_threads) {
        std::cerr << "Invalid arguments: require n > 0, R > 0, "
                  << "1 <= threads_per_block <= 1024, and "
                  << "threads_per_block >= 2R + 1.\n";
        return 1;
    }

    const unsigned int n = static_cast<unsigned int>(parsed_n);
    const unsigned int R = static_cast<unsigned int>(parsed_R);
    const unsigned int threads_per_block =
        static_cast<unsigned int>(parsed_threads);

    const std::size_t image_size = n;
    const std::size_t mask_size =
        2 * static_cast<std::size_t>(R) + 1;

    // Generate the input image and mask on the CPU.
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

    // Allocate the image, mask, and output arrays in device memory.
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

    // Copy the input arrays from host memory to device memory.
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

    // Time the stencil computation with CUDA events.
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

    // Copy the final output element to the CPU for printing.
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