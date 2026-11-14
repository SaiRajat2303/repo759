#include "vscale.cuh"

#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>

#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 512
#endif

static void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n",
                     operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char* argv[])
{
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s n\n", argv[0]);
        return EXIT_FAILURE;
    }

    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed_n = std::strtoull(argv[1], &end, 10);

    if (errno != 0 || end == argv[1] || *end != '\0' ||
        parsed_n == 0 ||
        parsed_n > std::numeric_limits<unsigned int>::max()) {
        std::fprintf(stderr, "n must be a positive integer.\n");
        return EXIT_FAILURE;
    }

    const unsigned int n = static_cast<unsigned int>(parsed_n);
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    constexpr unsigned int threads_per_block = THREADS_PER_BLOCK;

    // Allocate managed arrays and initialize them on the CPU.
    float* a = nullptr;
    float* b = nullptr;

    check_cuda(cudaMallocManaged(&a, bytes), "cudaMallocManaged(a)");
    check_cuda(cudaMallocManaged(&b, bytes), "cudaMallocManaged(b)");

    std::random_device rd;
    std::mt19937_64 generator(rd());
    std::uniform_real_distribution<float> distribution_a(-10.0f, 10.0f);
    std::uniform_real_distribution<float> distribution_b(0.0f, 1.0f);

    for (unsigned int i = 0; i < n; ++i) {
        a[i] = distribution_a(generator);
        b[i] = distribution_b(generator);
    }

    // Move the input arrays to the GPU before timing the kernel.
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");

    cudaMemLocation gpu_location{};
    gpu_location.type = cudaMemLocationTypeDevice;
    gpu_location.id = device;

    check_cuda(cudaMemPrefetchAsync(a, bytes, gpu_location, 0, 0),
               "cudaMemPrefetchAsync(a)");
    check_cuda(cudaMemPrefetchAsync(b, bytes, gpu_location, 0, 0),
               "cudaMemPrefetchAsync(b)");
    check_cuda(cudaDeviceSynchronize(), "sync after prefetch");

    const unsigned int num_blocks =
        (n + threads_per_block - 1) / threads_per_block;

    cudaEvent_t start{};
    cudaEvent_t stop{};
    check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    // Warm up the kernel outside the timed section. With a bounds check in
    // vscale, n=0 launches the kernel without changing b.
    vscale<<<1, threads_per_block>>>(a, b, 0);
    check_cuda(cudaGetLastError(), "warm-up kernel launch");
    check_cuda(cudaDeviceSynchronize(), "sync after warm-up");

    // Time only the vscale kernel. Record stop before waiting for completion.
    check_cuda(cudaEventRecord(start, 0), "record start event");
    vscale<<<num_blocks, threads_per_block>>>(a, b, n);
    check_cuda(cudaEventRecord(stop, 0), "record stop event");
    check_cuda(cudaGetLastError(), "vscale kernel launch");
    check_cuda(cudaEventSynchronize(stop), "sync stop event");

    float elapsed_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop),
               "cudaEventElapsedTime");

    // Print kernel time, then the first and last scaled elements.
    std::printf("%f\n%f\n%f\n",
                elapsed_ms, b[0], b[n - 1]);

    check_cuda(cudaEventDestroy(start), "destroy start event");
    check_cuda(cudaEventDestroy(stop), "destroy stop event");
    check_cuda(cudaFree(a), "cudaFree(a)");
    check_cuda(cudaFree(b), "cudaFree(b)");

    return EXIT_SUCCESS;
}