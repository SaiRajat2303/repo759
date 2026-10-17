#include "msort.h"
#include <cstdlib>
#include <iostream>
#include <random>

int main(int argc, char* argv[])
{
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " n t ts\n";
        return 1;
    }

    const long parsed_n = std::atol(argv[1]);
    const long parsed_t = std::atol(argv[2]);
    const long parsed_threshold = std::atol(argv[3]);

    if (parsed_n <= 0 || parsed_t < 1 || parsed_t > 20 ||
        parsed_threshold <= 0) {
        std::cerr
            << "n and ts must be positive; "
            << "t must be between 1 and 20.\n";
        return 1;
    }

    const std::size_t n = static_cast<std::size_t>(parsed_n);
    const int t = static_cast<int>(parsed_t);
    const std::size_t threshold =
        static_cast<std::size_t>(parsed_threshold);

    int* arr = new int[n];

    // Fixed seed keeps the input identical across benchmark runs.
    std::mt19937_64 generator(42);
    std::uniform_int_distribution<int> distribution(-1000, 1000);

    for (std::size_t i = 0; i < n; i++) {
        arr[i] = distribution(generator);
    }

    omp_set_dynamic(0);
    omp_set_num_threads(t);

    const double start = omp_get_wtime();
    msort(arr, n, threshold);
    const double stop = omp_get_wtime();

    const double elapsed_ms = (stop - start) * 1000.0;

    std::cout << arr[0] << '\n';
    std::cout << arr[n - 1] << '\n';
    std::cout << elapsed_ms << '\n';

    delete[] arr;

    return 0;
}