#include <cuda_runtime.h>
#include "vscale.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <random>

// Defaults to 512; can be overridden at compile time, e.g. -DTHREADS_PER_BLOCK=16.
#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 512
#endif

constexpr unsigned int NUM_THREADS = THREADS_PER_BLOCK;

// Print a useful message and stop if a CUDA call fails.
static void check_cuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n",
                     operation, cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char* argv[])
{
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s n\n", argv[0]);
        return 1;
    }

    const int parsed_n = std::atoi(argv[1]);
    if (parsed_n <= 0) {
        std::fprintf(stderr, "n must be a positive integer.\n");
        return 1;
    }

    const unsigned int n = static_cast<unsigned int>(parsed_n);
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);

    // Generate random inputs in the ranges specified by the assignment.
    std::random_device entropy_source;
    std::mt19937_64 generator(entropy_source());
    std::uniform_real_distribution<float> dist_a(-10.0f, 10.0f);
    std::uniform_real_distribution<float> dist_b(0.0f, 1.0f);

    // Allocate managed arrays, accessible by both the CPU and GPU.
    float* a = nullptr;
    float* b = nullptr;

    check_cuda(cudaMallocManaged(reinterpret_cast<void**>(&a), bytes),
               "cudaMallocManaged(a)");
    check_cuda(cudaMallocManaged(reinterpret_cast<void**>(&b), bytes),
               "cudaMallocManaged(b)");

    // Initialize the arrays on the CPU.
    for (unsigned int i = 0; i < n; ++i) {
        a[i] = dist_a(generator);
        b[i] = dist_b(generator);
    }

    // Prefetch the arrays to the GPU before timing the kernel.
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");

    cudaMemLocation gpu_location{};
    gpu_location.type = cudaMemLocationTypeDevice;
    gpu_location.id = device;

    check_cuda(cudaMemPrefetchAsync(a, bytes, gpu_location, 0, 0),
               "prefetch a to GPU");
    check_cuda(cudaMemPrefetchAsync(b, bytes, gpu_location, 0, 0),
               "prefetch b to GPU");

    // Calculate the number of blocks needed to cover all n elements.
    const unsigned int num_blocks = 1 + (n - 1) / NUM_THREADS;

    cudaEvent_t start;
    cudaEvent_t stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    // Time only the kernel with CUDA events.
    check_cuda(cudaEventRecord(start), "cudaEventRecord(start)");
    vscale<<<num_blocks, NUM_THREADS>>>(a, b, n);
    check_cuda(cudaGetLastError(), "vscale kernel launch");
    check_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
    check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");

    float elapsed_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop),
               "cudaEventElapsedTime");

    // Prefetch the result to the CPU before printing it.
    cudaMemLocation cpu_location{};
    cpu_location.type = cudaMemLocationTypeHost;

    check_cuda(cudaMemPrefetchAsync(b, bytes, cpu_location, 0, 0),
               "prefetch b to CPU");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    // Print kernel time, first result, and last result on separate lines.
    std::printf("%f\n%f\n%f\n", elapsed_ms, b[0], b[n - 1]);

    check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
    check_cuda(cudaFree(a), "cudaFree(a)");
    check_cuda(cudaFree(b), "cudaFree(b)");

    return 0;
}