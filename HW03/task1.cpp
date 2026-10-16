#include "matmul.h"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " n t\n";
        return 1;
    }

    const int n = std::atoi(argv[1]);
    const int t = std::atoi(argv[2]);

    if (n <= 0 || t < 1 || t > 20) {
        std::cerr << "Invalid matrix size or thread count.\n";
        return 1;
    }

    const std::size_t count = static_cast<std::size_t>(n) * n;

    float* A = new float[count];
    float* B = new float[count];
    float* C = new float[count]{};

    std::random_device rd;
    std::mt19937_64 generator(rd());
    std::uniform_real_distribution<float> distribution(-10.0f, 10.0f);

    for (std::size_t index = 0; index < count; index++) {
        A[index] = distribution(generator);
        B[index] = distribution(generator);
    }

    omp_set_dynamic(0);
    omp_set_num_threads(t);

    const double start = omp_get_wtime();
    mmul(A, B, C, n);
    const double stop = omp_get_wtime();

    const double elapsed_ms = (stop - start) * 1000.0;

    std::printf("%f\n%f\n%f\n", C[0], C[count - 1], elapsed_ms);

    delete[] A;
    delete[] B;
    delete[] C;

    return 0;
}
