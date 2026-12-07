// Test program for tiled matrix multiplication (matmul_1, matmul_2, matmul_3).
// Usage: ./task1 n block_dim

#include "matmul.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

// Fill a host array with random values:
// integers in [-10, 10] for int, reals in [-1, 1] for float/double.
template <typename T>
void fill_random(std::vector<T> &v, std::mt19937 &gen) {
  if constexpr (std::is_integral<T>::value) {
    std::uniform_int_distribution<int> dist(-10, 10);
    for (auto &x : v)
      x = static_cast<T>(dist(gen));
  } else {
    std::uniform_real_distribution<T> dist(-1.0, 1.0);
    for (auto &x : v)
      x = dist(gen);
  }
}

// Create A, B, C on the host, copy to the device, run the given
// matmul function, then print C[0], C[n*n-1], and the time in ms.
template <typename T, typename F>
void run_test(F matmul, unsigned int n, unsigned int block_dim,
              std::mt19937 &gen) {
  const size_t count = (size_t)n * n;
  const size_t bytes = count * sizeof(T);

  // Host matrices (row-major)
  std::vector<T> hA(count), hB(count), hC(count, T(0));
  fill_random(hA, gen);
  fill_random(hB, gen);

  // Device matrices
  T *dA, *dB, *dC;
  cudaMalloc((void **)&dA, bytes);
  cudaMalloc((void **)&dB, bytes);
  cudaMalloc((void **)&dC, bytes);

  cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dC, hC.data(), bytes, cudaMemcpyHostToDevice);

  // Time the matrix multiplication with CUDA events
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  matmul(dA, dB, dC, n, block_dim);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }

  // Copy the result back
  cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost);

  std::cout << hC[0] << "\n";
  std::cout << hC[count - 1] << "\n";
  std::cout << ms << "\n";

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
}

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

  std::mt19937 gen(759);

  run_test<int>(matmul_1, n, block_dim, gen);
  run_test<float>(matmul_2, n, block_dim, gen);
  run_test<double>(matmul_3, n, block_dim, gen);

  return 0;
}