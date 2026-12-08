// Errors: VOLT_REQUIRE in a loop, reported after the loop for the lowest failing item (wherever it ran); a host
// loop rethrows the exception of its lowest failing item.
#include <cstdio>
#include <stdexcept>
#include "VOLT/VOLT.hpp"

enum Failure : unsigned
{
    NegativeValue = 1
};

int main()
{
    const std::size_t n = 10000;
    VOLT::vector<double> value(n, 1.0);
    value[4321] = -1.0;
    value[7777] = -2.0;

    int ok = 0;
    try
    {
        VOLT_FOR(n, i)
        {
            VOLT_REQUIRE(value[i] > 0, NegativeValue);
            value[i] = VOLT::Sqrt(value[i]);
        };
    }
    catch(const VOLT::LoopError &error)
    {
        // A detailed report belongs on the host, where the data is at hand
        std::printf("%s (value %g)\n", error.what(), value[error.index()]);
        ok += error.index() == 4321 and error.code() == NegativeValue;
    }

    try
    {
        VOLT::HostFor(n, [&](std::size_t i) {
            if(i == 100 or i == 9000)
                throw std::runtime_error("bad item " + std::to_string(i));
        });
    }
    catch(const std::runtime_error &error)
    {
        std::printf("HostFor: %s\n", error.what());
        ok += std::string(error.what()) == "bad item 100";
    }
    return ok == 2 ? 0 : 1;
}
