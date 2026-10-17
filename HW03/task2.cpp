#include "convolution.h"
#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <algorithm>
#include <random>

//Acknowledgement: Used Gemini 3.8-Flash for Debug and code cleanup

// including the necessary libraries and the inclusive scan header file
using namespace std;
using namespace chrono;
// using the namespaces for the standard library and the chrono library

int main(int argc, char *argv[]){
    // Error Handling
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " n t\n";
        return 1;
    }
    // generating an nxn float matrix with random values between -10.0 and 10.0

    size_t n = atol(argv[1]); // getting the number of elements from the command line
    size_t t = atol(argv[2])
    cont size_t m = 3 ; // Making the size of mask 3 (question asks 3x3 mask)

    if (n <= 0 || t < 1 || t > 20) {
        std::cerr << "Invalid matrix size or thread count.\n";
        return 1;
    }

    random_device rd;
    mt19937_64 generator(rd());

    size_t image_size = n * n; // number of elements in the image
    size_t mask_size = m * m; // number of elements in the mask

    // Define the float distributions for the image and the mask
    uniform_real_distribution<float> image_distribution(-10.0f, 10.0f); // defining the distribution for elements in the image
    uniform_real_distribution<float> mask_distribution(-1.0f, 1.0f); // defining the distribution for elements in the mask

    // Using raw pointers and memory management for now
    float* image = new float[image_size];
    // Fill in the elements
    generate(image, image + image_size, [&]() {
        return image_distribution(generator);
    });

    float* mask = new float[mask_size];
    // Fill in the elements
    generate(mask, mask + mask_size, [&]() {
        return mask_distribution(generator);
    });

    // Creating the convolved output matrix 
    float* convolved = new float[image_size]; 

    omp_set_dynamic(0);
    omp_set_num_threads(t);

    const double start = omp_get_wtime();
    
    // Calling the convolve function
    convolve(image, convolved, n, mask, m);
    const double stop = omp_get_wtime();
    const double elapsed_ms = (stop - start) * 1000.0;

    printf("%f\n%f\n%f\n", convolved[0], convolved[image_size - 1], elapsed_ms);
    
    // Memory management - delete the allocated blocks after usage
    delete[] image;
    delete[] mask;
    delete[] convolved;

}