// The basics: VOLT::vector, a loop that runs where its feature is configured, and std::vector interoperation.
#include <cstdio>
#include <vector>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t n = 1000000;
    std::vector<double> input(n, 1.0);

    // Take the std::vector's buffer (no copy); y is created on the host
    VOLT::vector<double> x(std::move(input));
    VOLT::vector<double> y(n, 2.0);
    const double a = 3.0;

    // The loop statement form
    VOLT_FOR(n, i) { y[i] += a * x[i]; };

    // The function form, with a read-only view (never copied back from the device)
    VOLT::vector<const double> xRead = x;
    VOLT::For(n, VOLT_LAMBDA(std::size_t i) { y[i] += xRead[i]; });

    // Host code gets the std::vector itself (current: brought back if a loop wrote it on the device)
    const std::vector<double> &result = y.host();
    std::printf("y[0] = %g, y[n-1] = %g (expected 6)\n", result[0], result[n - 1]);
    return result[0] == 6.0 and result[n - 1] == 6.0 ? 0 : 1;
}
