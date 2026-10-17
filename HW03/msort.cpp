#include "msort.h"
#include <algorithm>

// Nonrecursive serial sort for small thresholds
static void selection_sort(int* arr, std::size_t n)
{
    for (std::size_t i = 0; i + 1 < n; ++i) {
        std::size_t min_index = i;

        for (std::size_t j = i + 1; j < n; ++j) {
            if (arr[j] < arr[min_index]) {
                min_index = j;
            }
        }

        if (min_index != i) {
            std::swap(arr[i], arr[min_index]);
        }
    }
}

static void merge_sort_recursive(
    int* arr,
    std::size_t n,
    std::size_t threshold)
{
    if (n <= 1) {
        return;
    }

    if (n < threshold) {
        // if below threshold use serial sort algorithm
        selection_sort(arr, n);
        return;
    }

    const std::size_t middle = n / 2;

    #pragma omp task
    {
        merge_sort_recursive(arr, middle, threshold);
    }

    #pragma omp task
    {
        merge_sort_recursive(arr + middle, n - middle, threshold);
    }

    // Both halves must finish sorting before merging.
    #pragma omp taskwait

    std::inplace_merge(arr, arr + middle, arr + n);
}

void msort(
    int* arr,
    const std::size_t n,
    const std::size_t threshold)
{
    if (n <= 1) {
        return;
    }

    #pragma omp parallel
    {
        #pragma omp single
        {
            merge_sort_recursive(arr, n, threshold);
        }
    }
}