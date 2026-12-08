#include "weights.hpp"
#include <iostream>

int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "inspect") {
        Weights weights(argv[2]);
        std::cout << argv[2] << ": " << weights.size() << " tensors\n";
        return 0;
    }
    std::cerr << "Usage: seedvr2 inspect CHECKPOINT\n";
    return 2;
} catch (const std::exception& error) {
    std::cerr << "seedvr2: " << error.what() << '\n';
    return 1;
}
