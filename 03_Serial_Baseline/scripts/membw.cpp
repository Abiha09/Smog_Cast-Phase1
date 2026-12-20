// Sustained memory-bandwidth probe (STREAM-triad style a[i] = b[i] + s*c[i]) at several
// working-set sizes, used by the performance model in 04_Baseline_Performance.pdf.
// Build: g++ -O2 -std=c++17 membw.cpp -o membw      Run: ./membw
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
int main() {
    const size_t sizes[] = {8192, 100000, 437000, 1750000, 8000000};   // elements per array
    for (size_t n : sizes) {
        std::vector<double> a(n, 1.0), b(n, 2.0), c(n, 0.5);
        const int inner = (int)std::max<size_t>(1, 20000000 / n);      // ~20M element-updates per timing
        double best = 1e30;
        for (int rep = 0; rep < 9; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < inner; ++k) {
                for (size_t i = 0; i < n; ++i) a[i] = b[i] + 3.0 * c[i];
                b[k % n] += a[k % n] * 1e-30;                          // keep the loop alive
            }
            auto t1 = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double>(t1 - t0).count() / inner);
        }
        std::printf("TRIAD working_set_MB=%.2f GBps=%.3f\n", 24.0 * n / 1e6, 24.0 * n / best / 1e9);
    }
    return 0;
}
