// A class whose method runs a loop: VOLT_CLASS_FOR copies the object into the loop (its VOLT::vector members
// become handles), since a pointer to the object would be invalid on a device.
#include <cstdio>
#include <vector>
#include "VOLT/VOLT.hpp"

class TableDecay
{
public:
    TableDecay(const std::vector<double> &rateTable, double tableStep) : table_(rateTable), step_(tableStep) {}

    // Removes rate(x) * dt from every item's value, the rate interpolated in a table
    void Apply(VOLT::vector<double> &value, VOLT::vector<const double> position, double dt) const
    {
        VOLT_CLASS_FOR(value.size(), i)
        {
            const double x = position[i] / step_;
            const std::size_t k = VOLT::Min(static_cast<std::size_t>(x), table_.size() - 2);
            const double w = x - static_cast<double>(k);
            value[i] -= dt * ((1 - w) * table_[k] + w * table_[k + 1]);
        };
    }

private:
    VOLT::vector<double> table_;
    double step_;
};

int main()
{
    const std::size_t n = 1000;
    VOLT::vector<double> value(n, 10.0), position(n, 2.5);
    const TableDecay decay({0.0, 1.0, 2.0, 3.0, 4.0}, 1.0);
    decay.Apply(value, position, 0.5);
    std::printf("value[0] = %g (expected 8.75)\n", value[0]);
    return value[0] == 8.75 ? 0 : 1;
}
