// Features: each part of a program runs where its feature is configured; here from a string, usually from the
// file named by VOLT_CONFIG. HostFor runs host-only code (std::vector, references, exceptions) on the host's threads.
#include <cstdio>
#include <vector>
#include "VOLT/VOLT.hpp"

int main()
{
    VOLT::ConfigureFromString("default        serial 1 0\n"
                              "example.mesh  openmp 4 0\n"
                              "example.particles    gpu    0 1\n");

    const std::size_t n = 1000;
    VOLT::vector<double> weight(n, 1.0);
    std::vector<double> scale(n, 2.0); // host-only data stays a std::vector

    VOLT_FOR("example.particles", n, i) { weight[i] *= 0.5; }; // the device (the host's threads without one)

    std::vector<double> &e = weight.host();
    VOLT::HostFor("example.mesh", n, [&](std::size_t i) { e[i] *= scale[i]; }); // OpenMP, 4 threads

    VOLT_FOR(n, i) { weight[i] += 1.0; }; // the default feature: serial

    for(const char *feature : {"", "example.mesh", "example.particles"})
        std::printf("feature '%s' runs on %s\n", feature, VOLT::BackendName(VOLT::GetExecution(feature).backend));
    std::printf("weight[0] = %g (expected 2)\n", weight[0]);
    return weight[0] == 2.0 ? 0 : 1;
}
