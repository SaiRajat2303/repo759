#include "scan.h"
#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <random>

//Acknowledgement: Used Gemini 3.8-Flash for Debug and code cleanup

// including the necessary libraries and the inclusive scan header file
using namespace std;
using namespace chrono;
// using the namespaces for the standard library and the chrono library

int main(int argc, char *argv[]){

    // Handle wrong inputs or missing arguments

    if (argc != 2) {
        cerr << "Usage: " << argv[0] << " n\n";
        return 1;
    }
    long n_check = atol(argv[1]); 
    if (n_check <= 0) {
        cerr << "n must be a positive integer.\n";
        return 1;
    }
    // setup a random number generator (float type between -1.0 and 1.0)
    random_device rd;
    mt19937_64 generator(rd());
    const float min = -1.0, max = 1.0; // setting the minimum and maximum values for the random numbers 
    // trying to make it parametrizable , next time we can just change the limits
    uniform_real_distribution<float> distribution(min, max);

    size_t n = atol(argv[1]); // getting the number of elements from the command line
    float *arr = (float*)malloc(n * sizeof(float));
	float *output = (float*)malloc(n * sizeof(float));
    // Allocating memory for the array and the output array
    for (size_t i = 0; i < n; i++) {
		arr[i] = distribution(generator);
        // generating a random number for the array
	}
    auto start = high_resolution_clock::now();
	scan(arr, output, n);
	auto stop = high_resolution_clock::now();
    //auto duration = duration_cast<milliseconds>(stop - start);
	auto duration_sec = duration_cast<duration<double, std::milli>>(stop - start);
	cout << duration_sec.count() << endl;
	cout << output[0] << endl;
	cout << output[n-1] << endl;

    free(arr);
    free(output);
    return 0;
}
    
    