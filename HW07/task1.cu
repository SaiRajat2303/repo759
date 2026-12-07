#include "matmul.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <random>

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: %s n block_dim\n", argv[0]);
    return 1;
  }

  const unsigned int n = std::strtoul(argv[1], nullptr, 10);
  const unsigned int block_dim = std::strtoul(argv[2], nullptr, 10);

  if (n == 0 || block_dim == 0 || block_dim > 32) {
    std::fprintf(stderr, "n must be > 0 and 0 < block_dim <= 32\n");
    return 1;
  }

  const size_t count = (size_t)n * n;

  // Random integers in [-10, 10]; stored as int, float or double below.
  std::mt19937 gen(759);
  std::uniform_int_distribution<int> distribution(-10, 10);

  // CUDA events for timing
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  float ms = 0.0f;

  // ---------------- matmul_1: int ----------------
  {
    int *A, *B, *C;
    cudaMallocManaged((void **)&A, count * sizeof(int));
    cudaMallocManaged((void **)&B, count * sizeof(int));
    cudaMallocManaged((void **)&C, count * sizeof(int));

    // Fill A and B (row-major). C is fully written by the kernel.
    for (size_t i = 0; i < count; i++) {
      A[i] = distribution(gen);
      B[i] = distribution(gen);
    }

    cudaEventRecord(start);
    matmul_1(A, B, C, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << C[0] << "\n";
    std::cout << C[count - 1] << "\n";
    std::cout << ms << "\n";

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
  }

  // ---------------- matmul_2: float ----------------
  {
    float *A, *B, *C;
    cudaMallocManaged((void **)&A, count * sizeof(float));
    cudaMallocManaged((void **)&B, count * sizeof(float));
    cudaMallocManaged((void **)&C, count * sizeof(float));

    for (size_t i = 0; i < count; i++) {
      A[i] = (float)distribution(gen);
      B[i] = (float)distribution(gen);
    }

    cudaEventRecord(start);
    matmul_2(A, B, C, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << C[0] << "\n";
    std::cout << C[count - 1] << "\n";
    std::cout << ms << "\n";

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
  }

  // ---------------- matmul_3: double ----------------
  {
    double *A, *B, *C;
    cudaMallocManaged((void **)&A, count * sizeof(double));
    cudaMallocManaged((void **)&B, count * sizeof(double));
    cudaMallocManaged((void **)&C, count * sizeof(double));

    for (size_t i = 0; i < count; i++) {
      A[i] = (double)distribution(gen);
      B[i] = (double)distribution(gen);
    }

    cudaEventRecord(start);
    matmul_3(A, B, C, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << C[0] << "\n";
    std::cout << C[count - 1] << "\n";
    std::cout << ms << "\n";

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return 0;
}