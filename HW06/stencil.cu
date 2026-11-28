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
    // Dynamic shared memory is allocated when the kernel is launched.
    // It holds the mask and this block's image tile
    extern __shared__ float shared[];

    const std::size_t tid = threadIdx.x;       // Thread's position within its block
    const std::size_t block_size = blockDim.x; // Number of threads in this block
    const std::size_t radius = R;
    const std::size_t mask_size = 2 * radius + 1;
    const std::size_t tile_size = block_size + 2 * radius;

    // Divide shared memory into two adjacent regions:
    // [ mask coefficients ][ image values, including left and right halos ]
    float* shared_mask = shared;
    float* shared_image = shared_mask + mask_size;

    // Global index this thread is responsible for producing.
    const std::size_t block_start = static_cast<std::size_t>(blockIdx.x) * block_size;
    const std::size_t i = block_start + tid;

    // Threads cooperatively copy the mask from device memory to shared memory.
    // The loop also works when the mask is longer than the block.
    for (std::size_t j = tid; j < mask_size; j += block_size) {
        shared_mask[j] = mask[j];
    }

    // Copy the image section needed by this block into shared memory.
    // The extra 2*radius positions are the halos needed by edge threads.
    // Values beyond the image boundaries use zero padding.
    for (std::size_t j = tid; j < tile_size; j += block_size) {
        // Map this shared-memory position back to an image index.
        // Subtracting radius accounts for the left halo.
        const long long image_index =
            static_cast<long long>(block_start) +
            static_cast<long long>(j) -
            static_cast<long long>(radius);

        if (image_index >= 0 &&
            static_cast<std::size_t>(image_index) < n) {
            shared_image[j] = image[image_index];
        } else {
            shared_image[j] = 0.0f;
        }
    }

    // Wait until every thread has finished loading shared memory.
    // All threads must reach this barrier, including threads with i >= n.
    __syncthreads();

    // The final block may contain threads whose output index is past the end.
    // Those threads helped load shared memory, but must not write an output.
    if (i < n) {
        float sum = 0.0f;

        // For output i, use the image neighborhood from i-R through i+R.
        // The matching mask coefficient is shared_mask[j].
        for (std::size_t j = 0; j < mask_size; ++j) {
            sum += shared_image[tid + j] * shared_mask[j];
        }

        output[i] = sum;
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
    if (n == 0 || threads_per_block == 0) {
        return;
    }

    const std::size_t radius = R;
    const std::size_t mask_size = 2 * radius + 1;
    const std::size_t tile_size =
        static_cast<std::size_t>(threads_per_block) + 2 * radius;

    // Request enough dynamic shared memory for the mask and image tile.
    const std::size_t shared_bytes =
        (mask_size + tile_size) * sizeof(float);

    // Round up so the final block covers any remaining image elements.
    const std::size_t num_blocks =
        (static_cast<std::size_t>(n) + threads_per_block - 1) /
        threads_per_block;

    // Launch one thread per output element, with the shared-memory size above.
    stencil_kernel<<<
        static_cast<unsigned int>(num_blocks),
        threads_per_block,
        shared_bytes
    >>>(image, mask, output, n, R);

    // Wait for the kernel to finish before returning.
    cudaDeviceSynchronize();
}