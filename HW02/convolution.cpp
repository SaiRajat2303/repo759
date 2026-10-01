#include "convolution.h"

// Uses the formulation for convolution specified in Assignment 2
// Recall the conditions for padding edges and corners (dealing with boundary)

void convolve(const float *image, float *output, std::size_t n, const float *mask, std::size_t m){

    // Making sure the output array doesn't have garbage at the start
    std::fill(output, output + n*n, 0.0f);

    // For the loop variables following the variable naming convention of formula (x,y,i,j)
    for( size_t x = 0; i < n; i++) {
        for ( size_t y = 0; j < n; j++) {
            for ( size_t i = 0; i < m; i++) {
                for (size_t j = 0; k <m; k++) {
                    output[x*n + y] +=  mask[k*m + l] * get_image_element((x + i - ((m-1)/2)), (y + j - (m-1)/2), n);
                }
            }
        }
    }
    // Such a nested loop implementation seems extremely inefficient
    // Look for possibilities to parallelise
}

float get_image_element(const float *image, size_t i, size_t j, size_t n) {
    // Getting the indices
    // This function implements the paddding logic for corners and edges for boundary handling
    bool i_in_bound = ((i >= 0) && (i < n));
    bool j_in_bound = ((j >= 0) && (j < n));

    if( i_in_bound && j_in_bound)
        return image[i*n + j];
    else if((!i_in_bound) && !(j_in_bound))
        return 0.0f; // corner padding
    else
        return 1.0f; // edge padding
}