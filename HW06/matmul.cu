// Simple implementation of matrix multiplication
// Matrix Multiplication - would use 2D threads in both X and Y dimensions.
// indexing the matrix as a row and column

#include <cuda_runtime.h>
#include "matmul.cuh"

// __global__ - marks the start of the kernel
__global__ void matmul_kernel(const float* A, const float* B, float* C, size_t n) {
	// Every single thread within this kernel , is going to execute the same code
	// Thereby, to differentiate the threads, we have to calculate some thread specific information
	// (Basically who am I in this grid)

	// 1D configuration
	const size_t position = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t matrix_size = n * n;
	if (position >= matrix_size) {
        return;
    }
	const size_t row = position / n;
    const size_t col = position % n;

    float sum = 0.0f;
    for (size_t k = 0; k < n; ++k) {
        sum += A[row * n + k] * B[k * n + col];
    }

    C[position] = sum;

}


// the header specified that A,B and C are nxn square matrices

void matmul(const float* A, const float* B, float* C, size_t n, unsigned int threads_per_block) {

	if (n == 0 || threads_per_block == 0) {
        return;
    }
	
	const size_t total = n * n;
   	const size_t num_blocks = (total + threads_per_block - 1) / threads_per_block;

    // Call kernel for matmul
    matmul_kernel<<<static_cast<unsigned int>(num_blocks),threads_per_block>>>(A, B, C, n); 
	// Kernel launches are asynchronous
	// cudaDeviceSynchronize(); -> not needed as task1.cu synchronises on the stop event

}