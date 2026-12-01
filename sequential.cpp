#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

int main(int argc, char* argv[]) {
    int n = 256;
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [matrix_dimension]\n";
        return 1;
    }
    if (argc == 2) {
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(argv[1], &end, 10);
        if (errno != 0 || end == argv[1] || *end != '\0' || parsed <= 0 ||
            parsed > std::numeric_limits<int>::max()) {
            std::cerr << "Matrix dimension must be a positive integer.\n";
            return 1;
        }
        n = static_cast<int>(parsed);
    }

    const std::size_t dimension = static_cast<std::size_t>(n);
    if (dimension > std::numeric_limits<std::size_t>::max() / dimension ||
        dimension * dimension > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
        std::cerr << "Matrix dimension is too large.\n";
        return 1;
    }
    const std::size_t count = dimension * dimension;
    std::vector<double> a(count), b(count), c(count, 0.0);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            a[static_cast<std::size_t>(i) * dimension + j] = ((i + j) % 7 + 1) / 7.0;
            b[static_cast<std::size_t>(i) * dimension + j] = ((i * 3 + j * 5) % 11 + 1) / 11.0;
        }
    }

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += a[static_cast<std::size_t>(i) * dimension + k] *
                       b[static_cast<std::size_t>(k) * dimension + j];
            }
            c[static_cast<std::size_t>(i) * dimension + j] = sum;
        }
    }
    const auto stop = std::chrono::steady_clock::now();

    double checksum = 0.0;
    for (double value : c) {
        checksum += value;
    }
    const std::chrono::duration<double> elapsed = stop - start;
    const double operations = 2.0 * static_cast<double>(n) * n * n;
    std::cout << "Sequential matrix multiplication\n"
              << "Dimension: " << n << " x " << n << '\n'
              << "Execution time: " << elapsed.count() << " seconds\n"
              << "Throughput: " << operations / elapsed.count() / 1e9 << " GFLOP/s\n"
              << "Speedup vs sequential: 1.0x (baseline)\n"
              << "Checksum: " << checksum << '\n';
    return 0;
}
