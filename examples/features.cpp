// Features: each part of a program runs where its feature is configured, here in code (VOLT_CONFIG names a file
// in the same format: "feature backend threads gpus" lines)
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    VOLT::ConfigureFromString("default         serial 1 0\n"
                              "example.fluxes  openmp 4 0\n"
                              "example.photons gpu    0 1\n");
    for(const char *feature : {"example.fluxes", "example.photons", "example.other"})
    {
        VOLT::Stage stage(feature);
        std::printf("%-16s runs on %s with %d host threads\n", feature, VOLT::BackendName(stage.backend()),
                    stage.Threads());
    }
    return 0;
}
