#include "matmul.h"
// omp.h is already included in header file.

void  mmul(const float* A, const float* B, float* C, const unsigned int n) {
    // Initialize C with zeros
    for(size_t i = 0; i < n*n; i++) {
        C[i] = 0;
    }

    // using collapse(n) - risky as it may cause a data race where 2 threads may overwrite the same element
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++){
		for (size_t k  = 0; k < n; k++) {
			for (size_t j = 0; j < n; j++) {
				C[i * n + j] += A[i * n + k] * B[k * n + j];
                // Formula to compute C[i,j] - remains the same
			}
		}
	}
}