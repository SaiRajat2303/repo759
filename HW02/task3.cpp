#include "matmul.h"
#include <iostream>
#include <chrono>
#include <cstddef>
#include <vector>
#include <random>
#include <algorithm>

using namespace std;
using namespace chrono;

int main(int argc, char *argv[]) {
    // set up random value generator for both matrices
    // Creating 1000x1000 square matrix
	const std::size_t n = 1000;

    double* A = new double[n * n];
    double* B = new double[n * n];
    double* C = new double[n * n]{}; // initialising result matric to zero

    std::random_device rd;
    std::mt19937_64 generator(rd());
    std::uniform_real_distribution<double> distribution(-10.0, 10.0);
    // Created A and B
    for (std::size_t index = 0; index < n * n; ++index) {
        A[index] = distribution(generator);
        B[index] = distribution(generator);
    }

    vector<double> A_vec, B_vec; // initialize the vector versions of A and B for mmul4
    for (size_t i = 0; i < n * n; i++) {
		A_vec.push_back(A[i]);
		B_vec.push_back(B[i]);
	}

    // Reset C before timing, since multiplication uses +=.
    std::fill(C, C + n * n, 0.0);

    // We can use templates instead of having 4 different function calls
    // However, the code below feels more intuitive and readable

    std::cout << n << '\n'; // Printing matrix dimension

    auto start = high_resolution_clock::now();
    mmul1(A, B, C, n);
    auto stop = high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = duration_cast<duration<double, std::milli>>(stop - start);
    std::cout << elapsed.count() << '\n';
    std::cout << C[n * n - 1] << '\n';

    // Resetting C
    std::fill(C, C + n * n, 0.0);
    start = high_resolution_clock::now();
    mmul2(A, B, C, n);
    stop = high_resolution_clock::now();
    elapsed = duration_cast<duration<double, std::milli>>(stop - start);
    std::cout << elapsed.count() << '\n';
    std::cout << C[n * n - 1] << '\n';

    // Resetting C again
    std::fill(C, C + n * n, 0.0);
    start = high_resolution_clock::now();
    mmul3(A, B, C, n);
    stop = high_resolution_clock::now();
    elapsed = duration_cast<duration<double, std::milli>>(stop - start);
    std::cout << elapsed.count() << '\n';
    std::cout << C[n * n - 1] << '\n';

    // Resetting C again and again
    std::fill(C, C + n * n, 0.0);
    start = high_resolution_clock::now();
    mmul4(A_vec, B_vec, C, n);
    stop = high_resolution_clock::now();
    elapsed = duration_cast<duration<double, std::milli>>(stop - start);
    std::cout << elapsed.count() << '\n';
    std::cout << C[n * n - 1] << '\n';

    delete[] A;
	delete[] B;
    delete[] C;

    // Don't need to bother about vectors , their memory management is handled cleanly
}