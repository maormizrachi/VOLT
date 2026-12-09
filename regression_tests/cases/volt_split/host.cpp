// Compiled with VOLT::volt_host only: the host compiler, no Kokkos
#include "VOLT/Host.hpp"
#ifdef KOKKOS_VERSION
#error "a VOLT::volt_host file must not see Kokkos"
#endif

void Fill(VOLT::vector<double> &values, std::size_t n)
{
    values.resize(n);
    for(std::size_t i = 0; i < n; ++i)
        values[i] = static_cast<double>(i);
}

double SumOnHost(const VOLT::vector<double> &values)
{
    double sum = 0;
    for(double value : values)
        sum += value;
    return sum;
}
