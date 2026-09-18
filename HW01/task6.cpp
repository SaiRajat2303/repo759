#include <iostream>
#include <cstdio>
#include <sstream> // for std::stringstream

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <N>\n";
        return 1;
    }
    
    // Set up a stringstream variable named convert, initialized with the input from argv[1]
    std::stringstream convert{ argv[1] }; 

    int N{};
    // Do the conversion and check if it succeeds
    if (!(convert >> N)) {
        std::cerr << "Error: Invalid integer provided.\n";
        return 1;
    }
    
    // b) Print 0 to N in ascending order with printf
    for (int i = 0; i <= N; ++i) {
        printf("%d", i);
        if (i < N) {
            printf(" ");
        }
    }
    printf("\n");

    // c) Print N to 0 in descending order with std::cout
    for (int i = N; i >= 0; --i) {
        std::cout << i;
        if (i > 0) {
            std::cout << " ";
        }
    }
    std::cout << "\n";

    return 0;
}