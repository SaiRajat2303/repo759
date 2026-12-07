// Tiled matrix multiplication using shared memory.
// Implements matmul_1 (int), matmul_2 (float), matmul_3 (double)

#include "matmul.cuh"
#include <cuda_runtime.h>

// Each block computes one block_dim x block_dim tile of C.
// Shared memory holds one tile of A followed by one tile of B
// (2 * block_dim * block_dim elements of type T), allocated dynamically.
template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
  extern __shared__ __align__(sizeof(double)) unsigned char smem[];
  const unsigned int bd = blockDim.x;
  T *As = reinterpret_cast<T *>(smem); // tile of A
  T *Bs = As + bd * bd;                 // tile of B

  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  const unsigned int row = blockIdx.y * bd + ty; // row of C
  const unsigned int col = blockIdx.x * bd + tx; // column of C

  T sum = 0;
  const unsigned int num_tiles = (n + bd - 1) / bd;

  for (unsigned int t = 0; t < num_tiles; t++) {
    const unsigned int a_col = t * bd + tx; // column of A to load
    const unsigned int b_row = t * bd + ty; // row of B to load

    // Load tiles, padding with zeros outside the matrix
    // (handles n not being a multiple of block_dim).
    As[ty * bd + tx] =
        (row < n && a_col < n) ? A[(size_t)row * n + a_col] : T(0);
    Bs[ty * bd + tx] =
        (b_row < n && col < n) ? B[(size_t)b_row * n + col] : T(0);

    __syncthreads(); // To make sure tiles are fully loaded before use

    for (unsigned int k = 0; k < bd; k++)
      sum += As[ty * bd + k] * Bs[k * bd + tx];

    __syncthreads(); // done with tiles before they are overwritten
  }

  if (row < n && col < n)
    C[(size_t)row * n + col] = sum;
}

// Shared host-side launcher: one kernel call, 2D configuration,
// ends with cudaDeviceSynchronize.
template <typename T>
__host__ static void matmul_launch(const T *A, const T *B, T *C,
                                   unsigned int n, unsigned int block_dim) {
  dim3 block(block_dim, block_dim);
  dim3 grid((n + block_dim - 1) / block_dim, (n + block_dim - 1) / block_dim);
  size_t shmem = 2 * (size_t)block_dim * block_dim * sizeof(T);

  matmul_kernel<T><<<grid, block, shmem>>>(A, B, C, n);
  cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n,
                       unsigned int block_dim) {
  matmul_launch<int>(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float *A, const float *B, float *C,
                       unsigned int n, unsigned int block_dim) {
  matmul_launch<float>(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double *A, const double *B, double *C,
                       unsigned int n, unsigned int block_dim) {
  matmul_launch<double>(A, B, C, n, block_dim);
}