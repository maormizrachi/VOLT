// Features: each part of a program runs where its feature is configured; here from a string, usually from the
// file named by VOLT_CONFIG. HostFor runs host-only code (std::vector, references, exceptions) on the host's threads.
#include <cstdio>
#include <vector>
#include "VOLT/VOLT.hpp"

int main()
{
    VOLT::ConfigureFromString("default        serial 1 0\n"
                              "example.hydro  openmp 4 0\n"
                              "example.rad    gpu    0 1\n");

    const std::size_t n = 1000;
    VOLT::vector<double> energy(n, 1.0);
    std::vector<double> volume(n, 2.0); // host-only data stays a std::vector

    VOLT_FOR("example.rad", n, i) { energy[i] *= 0.5; }; // the device (the host's threads without one)

    std::vector<double> &e = energy.host();
    VOLT::HostFor("example.hydro", n, [&](std::size_t i) { e[i] *= volume[i]; }); // OpenMP, 4 threads

    VOLT_FOR(n, i) { energy[i] += 1.0; }; // the default feature: serial

    for(const char *feature : {"", "example.hydro", "example.rad"})
        std::printf("feature '%s' runs on %s\n", feature, VOLT::BackendName(VOLT::GetExecution(feature).backend));
    std::printf("energy[0] = %g (expected 2)\n", energy[0]);
    return energy[0] == 2.0 ? 0 : 1;
}
