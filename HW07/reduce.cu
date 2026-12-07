// Parallel reduction: Kernel 4, "First Add During Global Load".
// Implements reduce_kernel and reduce as declared in reduce.cuh.

#include "reduce.cuh"
#include <cuda_runtime.h>

// Each block reduces 2 * blockDim.x elements of g_idata into one value,
// written to g_odata[blockIdx.x]. Each thread adds two elements while
// loading from global memory, then the block does a tree reduction in
// dynamically allocated shared memory (sequential addressing).
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
  extern __shared__ float sdata[];

  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

  // First add during global load (out-of-range elements count as 0)
  float sum = 0.0f;
  if (i < n)
    sum = g_idata[i];
  if (i + blockDim.x < n)
    sum += g_idata[i + blockDim.x];
  sdata[tid] = sum;
  __syncthreads();

  // Tree reduction in shared memory with sequential addressing.
  // Written so it also works when blockDim.x is not a power of 2:
  // at each step the upper part of the active range is folded onto
  // the lower part.
  for (unsigned int s = blockDim.x; s > 1;) {
    unsigned int half = (s + 1) / 2;
    if (tid < s - half)
      sdata[tid] += sdata[tid + half];
    __syncthreads();
    s = half;
  }

  if (tid == 0)
    g_odata[blockIdx.x] = sdata[0];
}

// Calls reduce_kernel repeatedly until one value remains. The input and
// output arrays are swapped after each call (ping-pong), so each pass reads
// the previous pass's partial sums. On return, (*input)[0] holds the sum.
__host__ void reduce(float **input, float **output, unsigned int N,
                     unsigned int threads_per_block) {
  unsigned int n = N;
  const unsigned int elems_per_block = 2 * threads_per_block;
  const size_t shmem = threads_per_block * sizeof(float);

  if (N == 0) {
    cudaDeviceSynchronize();
    return;
  }

  do {
    unsigned int num_blocks = (n + elems_per_block - 1) / elems_per_block;

    reduce_kernel<<<num_blocks, threads_per_block, shmem>>>(*input, *output,
                                                            n);

    // Partial sums are now in *output; make them the next input.
    float *tmp = *input;
    *input = *output;
    *output = tmp;

    n = num_blocks;
  } while (n > 1);

  cudaDeviceSynchronize();
}