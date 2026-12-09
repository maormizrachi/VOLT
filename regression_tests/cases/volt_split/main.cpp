// The loop file (VOLT::volt): it runs a loop on a vector the host-only file filled, which then reads the result
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

void Fill(VOLT::vector<double> &values, std::size_t n);
double SumOnHost(const VOLT::vector<double> &values);

int main()
{
    Report report;
    const std::size_t n = 1 << 16;
    for(VOLT::Backend backend : {VOLT::Backend::Device, VOLT::Backend::OpenMP, VOLT::Backend::Serial})
    {
        VOLT::SetExecution("test", backend, 4);
        VOLT::vector<double> values;
        Fill(values, n);
        VOLT::Stage stage("test");
        auto v = stage.Write(values);
        stage.For(n, VOLT_LAMBDA(std::size_t i) { v[i] *= 2.0; });
        const double expected = double(n) * double(n - 1);
        report.Check(std::string(VOLT::BackendName(backend)) + "_host_file_reads_loop_result",
                     SumOnHost(values) == expected);
    }
    return report.Finish();
}
