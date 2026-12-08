// Reductions: a sum, and the smallest value with its location (a CFL time step and the cell that sets it).
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t n = 100000;
    VOLT::vector<double> width(n), speed(n);
    VOLT_FOR(n, i)
    {
        width[i] = 1.0 + static_cast<double>(i % 97);
        speed[i] = 1.0 + static_cast<double>(i % 13);
    };

    const double total = VOLT::Reduce<VOLT::Sum<double>>(n, VOLT_LAMBDA(std::size_t i, double &sum) { sum += width[i]; });

    const double courant = 0.3;
    const auto dt = VOLT::Reduce<VOLT::MinLoc<double>>(n, VOLT_LAMBDA(std::size_t i, VOLT::ValueLocation<double> &smallest) {
        smallest.KeepMin(courant * width[i] / speed[i], i);
    });

    std::printf("total width %.1f, dt %.4f set by cell %zu\n", total, dt.value, dt.index);
    // The smallest width/speed is 1/13, first at the cell with i % 97 == 0 and i % 13 == 12: i = 194
    return dt.index == 194 ? 0 : 1;
}
