#include <cuda_runtime.h>
#include <stdio.h>
#include <iostream>

// Acknowledgements: Used Gemini 3 Pro for code debug and cleanup

__global__ void print_factorials()
{
    const int a = static_cast<int>(threadIdx.x) + 1;

    int factorial = 1; // need to initialize the factorial to 1 to prevent garbage value
    for (int i = 1; i <= a; ++i) {
        factorial *= i;
    }

    printf("%d!=%d\n", a, factorial);
}

int main()
{
    print_factorials<<<1, 8>>>();

    // Wait for the kernel to finish
    const cudaError_t error = cudaDeviceSynchronize(); 
    // Just doing a cudaSynchronise wouldnt be enough to catch an error
    // Thereby check if success or not
    if (error != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(error) << '\n';
        return 1;
    }

    return 0;
}