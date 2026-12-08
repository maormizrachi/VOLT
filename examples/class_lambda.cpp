// A class whose method runs a loop: VOLT_CLASS_FOR copies the object into the loop (its VOLT::vector members
// become handles), since a pointer to the object would be invalid on a device.
#include <cstdio>
#include <vector>
#include "VOLT/VOLT.hpp"

class Cooling
{
public:
    Cooling(const std::vector<double> &rateTable, double tableStep) : table_(rateTable), step_(tableStep) {}

    // Removes rate(T) * dt from every cell's energy
    void Apply(VOLT::vector<double> &energy, VOLT::vector<const double> temperature, double dt) const
    {
        VOLT_CLASS_FOR(energy.size(), i)
        {
            const double x = temperature[i] / step_;
            const std::size_t k = VOLT::Min(static_cast<std::size_t>(x), table_.size() - 2);
            const double w = x - static_cast<double>(k);
            energy[i] -= dt * ((1 - w) * table_[k] + w * table_[k + 1]);
        };
    }

private:
    VOLT::vector<double> table_;
    double step_;
};

int main()
{
    const std::size_t n = 1000;
    VOLT::vector<double> energy(n, 10.0), temperature(n, 2.5);
    const Cooling cooling({0.0, 1.0, 2.0, 3.0, 4.0}, 1.0);
    cooling.Apply(energy, temperature, 0.5);
    std::printf("energy[0] = %g (expected 8.75)\n", energy[0]);
    return energy[0] == 8.75 ? 0 : 1;
}
