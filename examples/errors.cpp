// Failures: a loop cannot throw (it may run on a GPU), so it records them; Check throws the lowest item's
#include <cstdio>
#include "VOLT/VOLT.hpp"

enum Code : unsigned
{
    NegativeDensity = 1
};

int main()
{
    VOLT::vector<double> density(1000, 1.0);
    density[123] = -1.0;
    density[456] = -2.0;

    VOLT::Stage stage("example.errors");
    auto d = stage.Read(density);
    auto fail = stage.Failures();
    stage.For(density.size(), VOLT_LAMBDA(std::size_t i) {
        if(d[i] < 0)
            fail(i, NegativeDensity);
    });
    try
    {
        stage.Check();
    }
    catch(const VOLT::LoopError &error)
    {
        std::printf("%s\n", error.what());
        return error.index() == 123 ? 0 : 1;
    }
    return 1;
}
