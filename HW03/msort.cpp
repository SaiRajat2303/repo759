#include "msort.h"
#include <algorithm>

// Nonrecursive binary insertion sort.
static void serial_sort(int* arr, std::size_t n)
{
    // When segment is below threshold
    for (std::size_t i = 1; i < n; ++i) {
        int* current = arr + i;
        int* position = std::upper_bound(arr, current, *current);
        std::rotate(position, current, current + 1);
    }
}

static void merge_sort_recursive(
    int* arr,
    std::size_t n,
    std::size_t threshold,
    int task_budget)
{
    if (n <= 1) {
        return;
    }

    if (n < threshold) {
        serial_sort(arr, n);
        return;
    }

    const std::size_t middle = n / 2;

    if (task_budget <= 1) {
        merge_sort_recursive(arr, middle, threshold, 1);
        merge_sort_recursive(arr + middle, n - middle, threshold, 1);
    } else {
        #pragma omp task
        {
            merge_sort_recursive(
                arr, middle, threshold, task_budget / 2);
        }

        #pragma omp task
        {
            merge_sort_recursive(
                arr + middle,
                n - middle,
                threshold,
                task_budget - task_budget / 2);
        }
        // Waiting for both
        #pragma omp taskwait
    }

    // Using library function for merge - high perf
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
            merge_sort_recursive(
                arr, n, threshold, omp_get_num_threads());
        }
    }
}