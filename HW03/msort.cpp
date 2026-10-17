#include "msort.h"
#include <vector>

// Nonrecursive serial sort for small segments.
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
            const int temp = arr[i];
            arr[i] = arr[min_index];
            arr[min_index] = temp;
        }
    }
}

// Merge sorted halves [0, middle) and [middle, n).
static void merge(
    int* arr,
    int* scratch,
    std::size_t middle,
    std::size_t n)
{
    std::size_t i = 0;
    std::size_t j = middle;
    std::size_t k = 0;

    while (i < middle && j < n) {
        if (arr[i] <= arr[j]) {
            scratch[k++] = arr[i++];
        } else {
            scratch[k++] = arr[j++];
        }
    }

    while (i < middle) {
        scratch[k++] = arr[i++];
    }

    while (j < n) {
        scratch[k++] = arr[j++];
    }

    for (std::size_t index = 0; index < n; ++index) {
        arr[index] = scratch[index];
    }
}

static void merge_sort_recursive(
    int* arr,
    int* scratch,
    std::size_t n,
    std::size_t threshold)
{
    if (n <= 1) {
        return;
    }

    if (n < threshold) {
        // Use serial sort low thresholds
        selection_sort(arr, n);
        return;
    }

    const std::size_t middle = n / 2;

    #pragma omp task
    {
        merge_sort_recursive(arr, scratch, middle, threshold);
    }

    #pragma omp task
    {
        merge_sort_recursive(
            arr + middle,
            scratch + middle,
            n - middle,
            threshold);
    }

    // Wait for both halves before reading and merging their results.
    #pragma omp taskwait

    merge(arr, scratch, middle, n);
}

void msort(
    int* arr,
    const std::size_t n,
    const std::size_t threshold)
{
    if (n <= 1) {
        return;
    }

    std::vector<int> scratch(n);
    int* scratch_data = scratch.data();

    #pragma omp parallel
    {
        #pragma omp single
        {
            merge_sort_recursive(arr, scratch_data, n, threshold);
        }
    }
}