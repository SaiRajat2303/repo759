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
    // generating an nxn float matrix with random values between -10.0 and 10.0

    random_device rd;
    mt19937_64 generator(rd());

    size_t n = atol(argv[1]); // getting the number of elements from the command line
    size_t m = atol(argv[2]); // getting the size of the mask from the command line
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

    auto start = high_resolution_clock::now();
    // Calling the convolve function
    convolve(image, convolved, n, mask, m);
    auto stop = high_resolution_clock::now();
    auto duration_sec = duration_cast<duration<double, std::milli>>(stop - start);

    cout << duration_sec.count() << endl;
    cout << convolved[0] << endl;
    cout << convolved[image_size-1] << endl;

    // Memory management - delete the allocated blocks after usage
    delete[] image;
    delete[] mask;
    delete[] convolved;

    // Comment thread for had we used vectors

    // creating the vector of size n^2
    // std::vector<float> image(image_size); 
    // We can pass the float pointer to the convolve function
    // Since the vector wont be resized, there's no dangling pointer issue!
    // Fill the vector using std::generate and a lambda function
    /* std::generate(image.begin(), image.end(), [&]() {
        return image_distribution(generator);
    });
    */
   
    // creating the vector of size m^2
    // Similar flow for mask generation
    /*std::vector<float> mask(mask_size); 
    std::generate(mask.begin(), mask.end(), [&]() {
        return mask_distribution(generator);
    });
    */

    // We can now call the convolve function and pass the pointers to the image and the mask
    // here the expectation might be to use raw pointer and memory allocation , but vectors are more convenient and safer
    // In case we used vectors , using .data() - helps us get the pointer to the first element of the vector
    /* Important Note - The pointer is only valid as long as the vector isn't resized
    in case the vector is resized , or some new elements are added to the vector and it exceeds its current capacity
    The vector will allocate a new memory block somewhere else and destroy the old one
    The copy of the old float* pointer, will now be a "dangling pointer" pointing to deleted memory. 
    Always re-fetch .data() if you suspect the vector might have been modified in size.
    float *image_ptr = image.data();
    float *mask_ptr = mask.data();
    */
    

}