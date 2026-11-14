#include "vscale.cuh"

// Each thread handles at most one element: b[i] = a[i] * b[i].
__global__ void vscale(
    const float* a,
    float* b,
    const std::size_t n)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < n) {
        b[i] = a[i] * b[i];
    }
}