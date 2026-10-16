#include "matmul.h"

void  mmul(const double* A, const double* B, double* C, const unsigned int n) {
    // Initialize C with zeros
    for(size_t i = 0; i < n*n; i++) {
        C[i] = 0;
    }

    // using collapse(n) - collapse n nested loops 
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < n; i++){
		for (size_t k = 0; k < n; k++) {
			for (size_t j = 0; j < n; j++) {
				C[i * n + j] += A[i * n + k] * B[k * n + j];
                // Formula to compute C[i,j] - remains the same
			}
		}
	}
}