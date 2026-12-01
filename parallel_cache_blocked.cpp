#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include <omp.h>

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
    std::vector<double> reference(count, 0.0);
    constexpr int block_size = 32;

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            a[static_cast<std::size_t>(i) * dimension + j] = ((i + j) % 7 + 1) / 7.0;
            b[static_cast<std::size_t>(i) * dimension + j] = ((i * 3 + j * 5) % 11 + 1) / 11.0;
        }
    }

    const auto baseline_start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += a[static_cast<std::size_t>(i) * dimension + k] *
                       b[static_cast<std::size_t>(k) * dimension + j];
            }
            reference[static_cast<std::size_t>(i) * dimension + j] = sum;
        }
    }
    const auto baseline_stop = std::chrono::steady_clock::now();
    const std::chrono::duration<double> baseline_elapsed = baseline_stop - baseline_start;

    const auto start = std::chrono::steady_clock::now();
#pragma omp parallel for collapse(2) schedule(static)
    for (int ii = 0; ii < n; ii += block_size) {
        for (int jj = 0; jj < n; jj += block_size) {
            const int i_end = (ii + block_size < n) ? ii + block_size : n;
            const int j_end = (jj + block_size < n) ? jj + block_size : n;
            for (int kk = 0; kk < n; kk += block_size) {
                const int k_end = (kk + block_size < n) ? kk + block_size : n;
                for (int i = ii; i < i_end; ++i) {
                    for (int k = kk; k < k_end; ++k) {
                        const double a_value = a[static_cast<std::size_t>(i) * dimension + k];
                        for (int j = jj; j < j_end; ++j) {
                            c[static_cast<std::size_t>(i) * dimension + j] +=
                                a_value * b[static_cast<std::size_t>(k) * dimension + j];
                        }
                    }
                }
            }
        }
    }
    const auto stop = std::chrono::steady_clock::now();

    double checksum = 0.0;
    bool correct = true;
    for (double value : c) {
        checksum += value;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const double tolerance = 1e-10 * (1.0 + std::abs(reference[i]));
        if (std::abs(c[i] - reference[i]) > tolerance) {
            correct = false;
            break;
        }
    }
    const std::chrono::duration<double> elapsed = stop - start;
    const double operations = 2.0 * static_cast<double>(n) * n * n;
    std::cout << "OpenMP parallel cache-blocked matrix multiplication\n"
              << "Dimension: " << n << " x " << n << '\n'
              << "Block size: " << block_size << '\n'
              << "Threads: " << omp_get_max_threads() << '\n'
              << "Sequential baseline time: " << baseline_elapsed.count() << " seconds\n"
              << "Execution time: " << elapsed.count() << " seconds\n"
              << "Throughput: " << operations / elapsed.count() / 1e9 << " GFLOP/s\n"
              << "Speedup vs sequential: "
              << baseline_elapsed.count() / elapsed.count() << "x\n"
              << "Correctness: " << (correct ? "PASS" : "FAIL") << '\n'
              << "Checksum: " << checksum << '\n';
    return correct ? 0 : 2;
}
