// This version uses cudaMallocManaged() - allocating into unified memory
#include "matmul.cuh"
#include <cuda.h>
#include <stdio.h>
#include <random>

int main(int argc, char *argv[]) {

    // Check if correct number of arguments are provided
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0]<< " <Matrix Size> <num_threads_per_block>\n";
        return 1;
    }

    // Taking in user inputs 
    size_t n = atol(argv[1]);
    size_t threads_per_block = atol(argv[2]);

    // Setting up a random number generator for the range specified -> [-1,1]
    std::random_device entropy_source;
	std::mt19937_64 generator(entropy_source()); 
	const float min = -1.0, max = 1.0; // The range for the random number generator is -1.0 to 1.0
    // Going with a Uniform real distribution
    std::uniform_real_distribution<float> distA(min, max);
	std::uniform_real_distribution<float> distB(min, max);

    // allocate array (matrixes A,B,C - stored in row major array format)
	float *ma, *mb, *mc;

    //Allocating a single pointer accessible by both GPU and CPU - cudaMallocManaged (Unified Memory)
    // This is different from cudaMalloc() - which allocates device-only memory
    // cudaMallocManaged() - gives you one pointer that can be read/written 
    // on the host and passed directly into a __global__ kernel.

    cudaMallocManaged((void **)&ma, sizeof(float) * n * n); 
    // cudaMallocManaged - makes use of unified memory (saving us the trouble that comes with cudaMemCpy)
    cudaMallocManaged((void **)&mb, sizeof(float) * n * n);
    cudaMallocManaged((void **)&mc, sizeof(float) * n * n);

    // Initialising the matrices
	for (size_t i = 0; i < n * n; i++) {
		ma[i] = distA(generator);
		mb[i] = distB(generator);
	}

    // A common strategy for matmul - is to use one thread per element of the resultant matrix.
    // That thread is responsible for calculating the output element 
    
    // At this point, we are ready to send everything off to the GPU
    // Now we shall see how to send it off to the GPU

    // to simplify and to make it intuitive about how we are going to index the elements of the output matrix
    // We will create a 2D grid of threads (can intutively access via a row and column pair)

    // Setup the timer for analysing the kernel time
    // set up timer
  	cudaEvent_t start;
  	cudaEvent_t stop;
  	cudaEventCreate(&start);
  	cudaEventCreate(&stop);

    // recording kernel time (Comment out CPU verification step while doing this)
  	cudaEventRecord(start);
  	matmul(ma, mb, mc, n, threads_per_block);
  	cudaEventRecord(stop);
  	cudaEventSynchronize(stop);

    // Get the elapsed time in milliseconds
	float ms;
	cudaEventElapsedTime(&ms, start, stop);
	
	// print out the last element of c and the time
  	printf("%f\n%f\n", mc[n * n - 1], ms);

    // Destroy CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop)
;  	
  	// clearn memory
  	cudaFree(ma);
  	cudaFree(mb);
  	cudaFree(mc); 	

}
