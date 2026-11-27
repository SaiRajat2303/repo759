// Simple implementation of matrix multiplication
// Matrix Multiplication - would use 2D threads in both X and Y dimensions.
// indexing the matrix as a row and column

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>
#include "matmul.cuh"

// __global__ - marks the start of the kernel
__global__ void matmul_kernel(const float* A, const float* B, float* C, size_t n) {
	// Every single thread within this kernel , is going to execute the same code
	// Thereby, to differentiate the threads, we have to calculate some thread specific information
	// (Basically who am I in this grid)
	// calculate the row and column number for the thread

	// Solving via a 2D configuration

	/*
	size_t row = blockIdx.y * blockDim.y + threadIdx.y
	size_t col = blockIdx.x * blockDim.x + threadIdx.x;

	// Note : What if we didn't have a perfect power of 2 square matrix for matmul (size is an input parameter)
	// In that case , some of the threads will be outside the rows and column bounds

	// Boundary check for matrix
	if(row < n && col < n) {
		// We can start the matrix multiplication here
		// Ever single thread is responsible for one element of the output matrix
		// Thereby, every single thread will go across one row and go across one column
		
		// Just a single for loop will do! for going across the entire matrix
		// Since this is a square matrice , the size for rows and columns is equal

		float accum = 0; // Every thread sees accum = 0 at the start when it executes this code and traverses its row and column
		for(size_t i =0; i < n; i++) {
			// We'll need some sort of an accumulation logic here
			accum += A[row*n + i] * B[i*n + col]

		}
		// Write back the result
		C[row*n + col] = accum; // Every threads computes a single element
	}
	else{
		return;
	}
	*/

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
// note: After the kernel call - make sure to use CUDA Device Synchronise

void matmul(const float* A, const float* B, float* C, size_t n, unsigned int threads_per_block) {

	if (n == 0 || threads_per_block == 0) {
        return;
    }
	
	const size_t total = n * n;
   	const size_t num_blocks = (total + threads_per_block - 1) / threads_per_block;

    // Call kernel for matmul
    matmul_kernel<<<static_cast<unsigned int>(num_blocks),threads_per_block>>>(A, B, C, n); 
	// Kernel launches are asynchronous
	// Thereby synchronise after a kernel launch
	// In some cases cudaMemCpy() calls work too - since its synchronous
	// But as we are using unified memory (cucaMallocManaged) - better to go for device synchronize
	// cudaDeviceSynchronize(); -> not needed as task1.cu synchronises on the stop event

	// call verify result function
	// verify_result(A,B,C,n); - Commented out while analysing kernel execution time
}

// Verification function on the CPU - comment out after testing
// We use cudaMallocManaged - so even the cpu can acces the matrices

void verify_result(const float* A, const float* B, float* C, size_t n) {
	// Important Note : 
	/*
	Below we are using exact floating-point equality, 
	which can fail because GPU arithmetic may round differently. 
	Ideally for testing, compare with a tolerance.
	*/

	float accum;
	// for every row ..
	for(size_t i =0; i< n; i++) {
		// for every column ..
		for(size_t j=0; j< n; j++) {
			accum = 0;
			// for every element in the row-column pair
			for(size_t k=0; k< n; k++) {
				accum += A[i*n + k] * B[k*n + j]; 
				// in A - we keep the column constant and move across the row
				// in B - we keep the row constant and move down the column
			}
			// Check each result
			assert (accum == C[i*n + j]);
		}
	}
}