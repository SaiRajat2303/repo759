#include "convolution.h"
#include <algorithm>

// Uses the formulation for convolution specified in Assignment 2
// Recall the conditions for padding edges and corners (dealing with boundary)

// Compiler reads from top to bottom - so define the function used in convolution() first

// Acknowledgement : Used Gemini-Flash 3.8 for debug and static casting syntax

float get_image_element(const float *image, long i, long j, size_t n) {
    // Getting the indices
    // This function implements the paddding logic for corners and edges for boundary handling
    // bool i_in_bound = ((i >= 0) && (i < n)); 
    // // This comparison is weird because n is unsigned size_t and i,j - are signed
    // Thereby static cast it!
    // Static casting n to int/long may lower its range because they are signed
    // Since i already has a non-negativity check first , static cast it to size_t
    bool i_in_bound = ((i >= 0) && (static_cast<size_t>(i) < n));
    bool j_in_bound = ((j >= 0) && (static_cast<size_t>(j) < n));

    if( i_in_bound && j_in_bound)
        return image[i*n + j];
    else if((!i_in_bound) && !(j_in_bound))
        return 0.0f; // corner padding
    else
        return 1.0f; // edge padding
}

void convolve(const float *image, float *output, std::size_t n, const float *mask, std::size_t m){

    // Making sure the output array doesn't have garbage at the start
    std::fill(output, output + n*n, 0.0f);

    // For the loop variables following the variable naming convention of formula (x,y,i,j)
    for( size_t x = 0; x < n; x++) {
        for ( size_t y = 0; y < n; y++) {
            for ( size_t i = 0; i < m; i++) {
                for (size_t j = 0; j <m; j++) {
                    // Note you have to static cast to long , because if x + i - ((m-1)/2) is negative
                    // their size data type would make them wrap around to a large positive number
                    // Cast operands before arithmetic to support negative coordinates.
                    // long provides a wider range than int on typical 64-bit Linux systems.
                    // thereby its safer to use long
                    long index_1 = static_cast<long>(x) + static_cast<long>(i) - static_cast<long>((m-1)/2);
                    long index_2 = static_cast<long>(y) + static_cast<long>(j) - static_cast<long>((m-1)/2);
                    output[x*n + y] +=  mask[i*m + j] * get_image_element(image, index_1, index_2, n);
                }
            }
        }
    }
    // Such a nested loop implementation seems extremely inefficient
    // Look for possibilities to parallelise
}

