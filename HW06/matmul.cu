// Simple implementation of matrix multiplication
// Matrix Multiplication - would use 2D threads in both X and Y dimensions.
// indexing the matrix as a row and column

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <vector>

#include "matmul.cuh"

// __global__ - marks the start of the kernel
__global__ void matmul_kernel(const float* A, const float* B, float* C, size_t n) {
    size_t position = blockIdx.x * blockDim.x + threadIdx.x;
	size_t matrix_size = n * n;
	if (position < matrix_size) {
		for (size_t k = 0; k < n; k++) {
			C[position] += A[position + k] * B[k * n + position % n];
		}
	} else {
		return;
	}
}

// the header specified that A,B and C are nxn square matrices
// note: After the kernel call - make sure to use CUDA Device Synchronise

void matmul(const float* A, const float* B, float* C, size_t n, unsigned int threads_per_block) {
    // initialise memory
	memset(C, 0, n*n*sizeof(float));

    size_t num_block = (threads_per_block - 1 + n * n) / threads_per_block;
    // num_block - is basically blockDim (and note that we have a 1D kernel configuration)

    // Call kernel for matmul
    matmul_kernel<<<num_block, threads_per_block>>>(A, B, C, n);
	cudaDeviceSynchronize();
}