#include "reduce.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <vector>

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: %s N threads_per_block\n", argv[0]);
    return 1;
  }

  const unsigned int N = std::strtoul(argv[1], nullptr, 10);
  const unsigned int threads_per_block = std::strtoul(argv[2], nullptr, 10);

  if (N == 0 || threads_per_block == 0 || threads_per_block > 1024) {
    std::fprintf(stderr, "N must be > 0 and 0 < threads_per_block <= 1024\n");
    return 1;
  }

  // Host array of length N with random values in [-1, 1]
  std::vector<float> host_input(N);
  std::mt19937 gen(759);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (unsigned int i = 0; i < N; i++)
    host_input[i] = dist(gen);

  // Device input array, copied from the host
  float *input;
  cudaMalloc((void **)&input, (size_t)N * sizeof(float));
  cudaMemcpy(input, host_input.data(), (size_t)N * sizeof(float),
             cudaMemcpyHostToDevice);

  // Device output array: one element per block of the first kernel call.
  // Each block reduces 2 * threads_per_block elements (first add during
  // load).
  const unsigned int num_blocks =
      (N + 2 * threads_per_block - 1) / (2 * threads_per_block);
  float *output;
  cudaMalloc((void **)&output, (size_t)num_blocks * sizeof(float));

  // Time the reduction with CUDA events
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  reduce(&input, &output, N, threads_per_block);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  // reduce swaps the pointers as it goes; the sum is now in input[0]
  float sum = 0.0f;
  cudaMemcpy(&sum, input, sizeof(float), cudaMemcpyDeviceToHost);

  std::cout << sum << "\n";
  std::cout << ms << "\n";

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(input);
  cudaFree(output);
  return 0;
}