// y = a x + y, where the default feature runs (VOLT_CONFIG or OMP_NUM_THREADS)
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t n = 1 << 20;
    VOLT::vector<double> x(n, 1.0), y(n, 2.0);
    const double a = 3.0;

    VOLT::Stage stage;
    auto xs = stage.Read(x);
    auto ys = stage.Write(y);
    stage.For(n, VOLT_LAMBDA(std::size_t i) { ys[i] = a * xs[i] + ys[i]; });

    std::printf("y[0] = %g (expected 5), on %s\n", y[0], VOLT::BackendName(stage.backend()));
    return y[0] == 5.0 ? 0 : 1;
}
