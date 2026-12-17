// A loop in a member function: its members go to locals (a loop on a GPU cannot use `this`), and on nvcc the
// function is public
#include <cstdio>
#include "VOLT/VOLT.hpp"

class Heater
{
public:
    Heater(double rate, std::size_t cells) : rate_(rate), temperature_(cells, 300.0) {}

    void Step(double dt)
    {
        VOLT::Stage stage("example.heater");
        double *temperature = stage.Write(this->temperature_);
        const double increase = this->rate_ * dt;
        stage.For(this->temperature_.size(), VOLT_LAMBDA(std::size_t i) { temperature[i] += increase; });
    }

    double Temperature(std::size_t i) const { return this->temperature_[i]; }

private:
    double rate_;
    VOLT::vector<double> temperature_;
};

int main()
{
    Heater heater(10.0, 1000);
    for(int step = 0; step < 10; ++step)
        heater.Step(0.5);
    std::printf("T = %g (expected 350)\n", heater.Temperature(0));
    return heater.Temperature(999) == 350.0 ? 0 : 1;
}
