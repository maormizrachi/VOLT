// Features: each part of a program runs where its feature is configured, here in code (VOLT_CONFIG names a file
// that does the same: "feature backend threads gpus" lines)
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    VOLT::SetExecution("", VOLT::Backend::Serial, 1);
    VOLT::SetExecution("example.fluxes", VOLT::Backend::OpenMP, 4);
    VOLT::SetExecution("example.photons", VOLT::Backend::Device, 0, 1);
    for(const char *feature : {"example.fluxes", "example.photons", "example.other"})
    {
        VOLT::Stage stage(feature);
        std::printf("%-16s runs on %s with %d host threads\n", feature, VOLT::BackendName(stage.backend()),
                    stage.Threads());
    }
    return 0;
}
