#include <omp.h>
#include "matmul.h"
#include <iostream>
#include <cstddef>
#include <chrono>
#include <vector>
#include <random>
#include <algorithm>

using namespace std;

int main(int argc, char *argv[]) {

    // Adding faulty input handling logic
    if(argc != 3) {
        std::cerr<<"Usage: " <<argv[0] << " n t\n";
        return 1;
    }

	int n = atoi(argv[1]);
	int t = atoi(argv[2]); // number of threads to be used

    if(n <= 0 || t < 1 || t > 20) {
        std::cerr < "Invalid matrix size or thread count. \n"
        return 1;
    }


    const size_t count = static_cast<size_t>(n) * n;
	
	float *A = new float [count]
	float *B = new float [count]
	float *C = new float [count]{};

    std::random_device rd;
    std::mt19937_64 generator(rd());
    std::uniform_real_distribution<double> distribution(-10.0, 10.0);
    // Created A and B
	
	for (std::size_t index = 0; index < n * n; ++index) {
        A[index] = distribution(generator);
        B[index] = distribution(generator);
    }

    omp_set_dynamic(0); // disables OpenMP's automatic adjustment of the number of threads
	// set number of threads to be used
	omp_set_num_threads(t);
	//
	double start = omp_get_wtime();
	mmul(A, B, C, n);
	double end = omp_get_wtime();
	double elapsed = (end - start) * 1000; // Returns elapsed time in seconds - thereby need to multiply by 1000 for ms reporting
	printf("%f\n%f\n%f\n", C[0], C[n*n-1], elapsed);

    delete[] A;
    delete[] B;
    delete[] C;

    return 0;
}