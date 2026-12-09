// Every backend VOLT has runs the same program; results must be identical bit for bit across them (the device's
// floating-point sums may differ in the last bits, so they are compared with a tolerance).
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

namespace
{
struct Results
{
    std::vector<double> field;
    double sum = 0;
    VOLT::ValueLocation<double> smallest{};
    double largest = 0;
    std::vector<long> offsets;
    long total = 0;
    std::vector<double> nested;
};

VOLT_INLINE_FUNCTION double Wave(std::size_t i)
{
    return VOLT::Sin(0.001 * static_cast<double>(i)) * VOLT::Exp(-1e-6 * static_cast<double>(i));
}

class Scaler
{
public:
    explicit Scaler(double factor) : factor_(factor) {}

    // A member function: the members the loop uses go to locals
    void Apply(VOLT::vector<double> &values) const
    {
        VOLT::Stage stage("test");
        auto v = stage.Write(values);
        const double factor = this->factor_;
        stage.For(v.size(), VOLT_LAMBDA(std::size_t i) { v[i] *= factor; });
    }

private:
    double factor_;
};

Results Run()
{
    const std::size_t n = 1000003;
    Results results;
    VOLT::vector<double> field(n, VOLT::uninitialized);
    {
        VOLT::Stage stage("test");
        auto f = stage.Write(field);
        stage.For(n, VOLT_LAMBDA(std::size_t i) { f[i] = Wave(i); });
    }
    Scaler(1.5).Apply(field);
    VOLT::Stage stage("test");
    auto read = stage.Read(field);
    results.sum = stage.Sum<double>(n, VOLT_LAMBDA(std::size_t i) { return read[i]; });
    results.smallest = stage.MinLoc<double>(n, VOLT_LAMBDA(std::size_t i) { return read[i]; });
    results.largest = stage.Max<double>(n, VOLT_LAMBDA(std::size_t i) { return read[i]; });
    VOLT::vector<long> counts(n, VOLT::uninitialized);
    auto c = stage.Write(counts);
    stage.For(n, VOLT_LAMBDA(std::size_t i) { c[i] = static_cast<long>(i % 7); });
    results.total = stage.ExclusiveScan(counts);
    results.offsets = counts.to_std();

    // Stages inside a host loop run serially on their thread
    const std::size_t blocks = 64, perBlock = 1000;
    VOLT::vector<double> nested(blocks * perBlock);
    VOLT::HostParallelFor("test", blocks, [&](std::size_t block) {
        VOLT::Stage inner("test");
        auto out = inner.Write(nested);
        inner.For(perBlock, VOLT_LAMBDA(std::size_t j) { out[block * perBlock + j] = Wave(block * perBlock + j); });
    });
    results.nested = nested.to_std();
    results.field = field.to_std();
    return results;
}

bool Same(const std::vector<double> &a, const std::vector<double> &b, double tolerance)
{
    if(a.size() != b.size())
        return false;
    for(std::size_t i = 0; i < a.size(); ++i)
        if(std::fabs(a[i] - b[i]) > tolerance * (1 + std::fabs(a[i])))
            return false;
    return true;
}
} // namespace

int main()
{
    Report report;
    VOLT::SetExecution("test", VOLT::Backend::Serial);
    const Results serial = Run();
    // sum of i % 7 for i < 1000003 = 142857 cycles of 21, plus 0 + 1 + 2 + 3
    report.Check("serial_scan_total", serial.total == 3000003 and serial.offsets[1000002] == 3000000);

    for(int threads : {1, 2, 3, 4, 8})
    {
        VOLT::SetExecution("test", VOLT::Backend::OpenMP, threads);
        const Results openmp = Run();
        const std::string name = "openmp_" + std::to_string(threads) + "_threads_";
        report.Check(name + "field", Same(openmp.field, serial.field, 0));
        report.Check(name + "sum_bitwise", std::memcmp(&openmp.sum, &serial.sum, sizeof(double)) == 0);
        report.Check(name + "minloc", openmp.smallest.value == serial.smallest.value and
                                          openmp.smallest.index == serial.smallest.index);
        report.Check(name + "max", openmp.largest == serial.largest);
        report.Check(name + "scan", openmp.offsets == serial.offsets and openmp.total == serial.total);
        report.Check(name + "nested", Same(openmp.nested, serial.nested, 0));
    }

    if(VOLT::HasKokkos())
    {
        VOLT::SetExecution("test", VOLT::Backend::Device);
        const Results device = Run();
        report.Check("device_field", Same(device.field, serial.field, 1e-14));
        report.Check("device_sum", std::fabs(device.sum - serial.sum) <= 1e-9 * std::fabs(serial.sum));
        report.Check("device_minloc", device.smallest.index == serial.smallest.index);
        report.Check("device_scan", device.offsets == serial.offsets and device.total == serial.total);
        report.Check("device_nested", Same(device.nested, serial.nested, 1e-14));
    }
    else
    {
        // Without Kokkos, a feature configured for the device runs on the host's threads
        VOLT::SetExecution("test", VOLT::Backend::Device);
        const Results fallback = Run();
        report.Check("device_falls_back_to_host", Same(fallback.field, serial.field, 0) and
                                                      std::memcmp(&fallback.sum, &serial.sum, sizeof(double)) == 0);
    }
    return report.Finish();
}
