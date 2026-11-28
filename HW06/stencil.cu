#include "stencil.cuh"

#include <cuda_runtime.h>
#include <cstddef>

__global__ void stencil_kernel(
    const float* image,
    const float* mask,
    float* output,
    unsigned int n,
    unsigned int R)
{
    // Dynamic shared memory holds the mask, image tile, and block output.
    extern __shared__ float shared[];

    const std::size_t tid = threadIdx.x;
    const std::size_t block_size = blockDim.x;
    const std::size_t radius = R;
    const std::size_t mask_size = 2 * radius + 1;
    const std::size_t tile_size = block_size + 2 * radius;

    float* shared_mask = shared;
    float* shared_image = shared_mask + mask_size;
    float* shared_output = shared_image + tile_size;

    const std::size_t block_start =
        static_cast<std::size_t>(blockIdx.x) * block_size;
    const std::size_t i = block_start + tid;

    // Copy the complete mask into shared memory.
    for (std::size_t j = tid; j < mask_size; j += block_size) {
        shared_mask[j] = mask[j];
    }

    // Copy this block's image values and halo into shared memory.
    // The assignment specifies that out-of-range image values are 1.
    for (std::size_t j = tid; j < tile_size; j += block_size) {
        const long long image_index =
            static_cast<long long>(block_start) +
            static_cast<long long>(j) -
            static_cast<long long>(radius);

        if (image_index >= 0 &&
            static_cast<std::size_t>(image_index) < n) {
            shared_image[j] = image[image_index];
        } else {
            shared_image[j] = 1.0f;
        }
    }

    // All threads must reach this barrier before using the shared data.
    __syncthreads();

    // Compute one output per thread. Threads past the end still participate
    // in the barriers, but do not write to the output array.
    float sum = 0.0f;
    if (i < n) {
        for (std::size_t j = 0; j < mask_size; ++j) {
            sum += shared_image[tid + j] * shared_mask[j];
        }
    }

    // Store each block result in shared memory before copying it to global.
    shared_output[tid] = sum;
    __syncthreads();

    if (i < n) {
        output[i] = shared_output[tid];
    }
}

void stencil(
    const float* image,
    const float* mask,
    float* output,
    unsigned int n,
    unsigned int R,
    unsigned int threads_per_block)
{
    const std::size_t radius = R;
    const std::size_t mask_size = 2 * radius + 1;

    if (n == 0 ||
        threads_per_block == 0 ||
        static_cast<std::size_t>(threads_per_block) < mask_size) {
        return;
    }

    const std::size_t tile_size =
        static_cast<std::size_t>(threads_per_block) + 2 * radius;

    // Reserve shared memory for mask, image tile, and block output.
    const std::size_t shared_bytes =
        (mask_size + tile_size + threads_per_block) * sizeof(float);

    const std::size_t num_blocks =
        (static_cast<std::size_t>(n) + threads_per_block - 1) /
        threads_per_block;

    stencil_kernel<<<
        static_cast<unsigned int>(num_blocks),
        threads_per_block,
        shared_bytes
    >>>(image, mask, output, n, R);

    // task2.cu synchronizes by waiting for its stop event.
}