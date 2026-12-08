// Asynchronous loops: their data is current after Wait; Wait throws what they failed with.
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

int main()
{
    Report report;
    for(VOLT::Backend backend : {VOLT::Backend::Serial, VOLT::Backend::OpenMP, VOLT::Backend::Device})
    {
        VOLT::SetExecution("test", backend, 4);
        const std::string name = VOLT::BackendName(backend);
        const std::size_t n = 1 << 20;
        VOLT::vector<double> values(n, 2.0);
        VOLT::Event done = VOLT::ForAsync("test", n, VOLT_LAMBDA(std::size_t i) { values[i] = values[i] * values[i]; });
        while(not done.Ready())
        {
        }
        done.Wait();
        report.Check(name + "_result", values[0] == 4.0 and values[n - 1] == 4.0);

        VOLT::Event failing = VOLT::ForAsync("test", n, VOLT_LAMBDA(std::size_t i) { VOLT_REQUIRE(i != 12345, 2); });
        std::size_t index = 0;
        try
        {
            failing.Wait();
        }
        catch(const VOLT::LoopError &error)
        {
            index = error.index();
        }
        report.Check(name + "_failure_at_wait", index == 12345);
    }
    return report.Finish();
}
