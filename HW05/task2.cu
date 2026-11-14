#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>

// Acknowledgements: Used Gemini 3 Pro for code debug and cleanup

// Print a useful error message and stop if a CUDA operation fails - this is actually very useful
static void checkCuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n",
                     operation, cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

// Each thread computes a * threadIdx.x + blockIdx.x
// and writes to its own array element.
__global__ void randSumKernel(int* dA, int a)
{
    const int x = static_cast<int>(threadIdx.x);
    const int y = static_cast<int>(blockIdx.x);

    // With 2 blocks of 8 threads, this produces indices 0 through 15.
    const int index = y * static_cast<int>(blockDim.x) + x;

    dA[index] = a * x + y;
}

int main()
{
    constexpr int numBlocks = 2;
    constexpr int numThreads = 8;
    constexpr int numElements = numBlocks * numThreads;

    // Generate one random integer on the host; all GPU threads use this value.
    std::random_device entropySource;
    std::mt19937_64 generator(entropySource());
    std::uniform_int_distribution<int> distribution(0, 10);
    const int a = distribution(generator);

    int* dA = nullptr;
    int hA[numElements];

    // Allocate space for 16 integers on the GPU.
    checkCuda(
        cudaMalloc(reinterpret_cast<void**>(&dA),
                   numElements * sizeof(int)),
        "cudaMalloc"
    );

    // Launch 2 blocks with 8 threads in each block.
    randSumKernel<<<numBlocks, numThreads>>>(dA, a);

    // Check for launch errors, then wait for the kernel to finish.
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "kernel execution");

    // Copy the 16 computed integers back to the host.
    checkCuda(
        cudaMemcpy(hA, dA, numElements * sizeof(int),
                   cudaMemcpyDeviceToHost),
        "cudaMemcpy"
    );

    // Print all values on one line, separated by single spaces.
    for (int i = 0; i < numElements; ++i) {
        if (i > 0) {
            std::cout << ' ';
        }
        std::cout << hA[i];
    }
    std::cout << '\n';

    checkCuda(cudaFree(dA), "cudaFree");
    return 0;
}