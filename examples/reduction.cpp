// Reductions: a sum, and the smallest value with its item (deterministic on the host for any thread count)
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t n = 1000000;
    VOLT::vector<double> values(n);
    for(std::size_t i = 0; i < n; ++i)
        values[i] = VOLT::Sin(0.001 * double(i));

    VOLT::Stage stage("example.reduce");
    auto v = stage.Read(values);
    const double sum = stage.Sum<double>(n, VOLT_LAMBDA(std::size_t i) { return v[i]; });
    const VOLT::ValueLocation<double> low = stage.MinLoc<double>(n, VOLT_LAMBDA(std::size_t i) { return v[i]; });
    std::printf("sum %.15g, minimum %g at %zu\n", sum, low.value, low.index);
    return 0;
}
