// Configuration: VOLT_CONFIG is read on first use (a missing or malformed file throws, at every lookup, until it is
// fixed); SetExecution overrides it; unknown features use their nearest configured parent, then the default feature.
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

namespace
{
// Whether looking up a feature throws `Error`
template<typename Error>
bool LookupThrows()
{
    try
    {
        (void)VOLT::GetExecution("solver.fluxes");
    }
    catch(const Error &)
    {
        return true;
    }
    return false;
}

void WriteFile(const char *path, const std::string &text)
{
    std::ofstream file(path);
    file << text;
}
} // namespace

int main()
{
    Report report;
    setenv("VOLT_CONFIG", "no_such_file.conf", 1);
    report.Check("missing_file_throws", LookupThrows<std::runtime_error>());
    report.Check("missing_file_throws_again", LookupThrows<std::runtime_error>());

    WriteFile("volt_config_bad.conf", "x warp 1 0\n");
    setenv("VOLT_CONFIG", "volt_config_bad.conf", 1);
    report.Check("bad_backend_throws", LookupThrows<std::invalid_argument>());
    WriteFile("volt_config_bad.conf", "x openmp 1\n");
    report.Check("bad_line_throws", LookupThrows<std::runtime_error>());

    WriteFile("volt_config_test.conf", "# feature backend threads gpus\n"
                                       "default      serial 1 0\n"
                                       "solver.fluxes   openmp 3 0   # a comment\n"
                                       "\n"
                                       "solver.particles gpu 0 1\n");
    setenv("VOLT_CONFIG", "volt_config_test.conf", 1);
    const VOLT::Execution fluxes = VOLT::GetExecution("solver.fluxes");
    report.Check("file_feature", fluxes.backend == VOLT::Backend::OpenMP and fluxes.threads == 3);
    report.Check("file_default", VOLT::GetExecution().backend == VOLT::Backend::Serial);
    report.Check("unknown_feature_uses_default", VOLT::GetExecution("solver.mesh").backend == VOLT::Backend::Serial);
    const VOLT::Execution child = VOLT::GetExecution("solver.fluxes.hllc");
    report.Check("child_uses_parent", child.backend == VOLT::Backend::OpenMP and child.threads == 3);
    report.Check("prefix_is_not_parent", VOLT::GetExecution("solver.fluxesx").backend == VOLT::Backend::Serial);
    const VOLT::Execution transport = VOLT::GetExecution("solver.particles");
    report.Check("file_gpu", transport.backend == VOLT::Backend::Device and transport.gpus == 1);

    VOLT::SetExecution("solver.fluxes", VOLT::Backend::Serial);
    report.Check("set_execution", VOLT::GetExecution("solver.fluxes").backend == VOLT::Backend::Serial);
    report.Check("child_follows_parent_change", VOLT::GetExecution("solver.fluxes.hllc").backend == VOLT::Backend::Serial);
    VOLT::SetExecution("solver.fluxes.hllc", VOLT::Backend::OpenMP, 2);
    report.Check("child_own_setting", VOLT::GetExecution("solver.fluxes.hllc").threads == 2 and
                 VOLT::GetExecution("solver.fluxes").backend == VOLT::Backend::Serial);

    VOLT::SetExecution("", VOLT::Backend::OpenMP, 2);
    report.Check("set_default", VOLT::GetExecution("anything").backend == VOLT::Backend::OpenMP);

    // Loops run whatever the feature's backend (a device without Kokkos runs on the host's threads)
    VOLT::SetExecution("solver.particles", VOLT::Backend::Device);
    VOLT::vector<double> values(1000, 1.0);
    VOLT::Stage stage("solver.particles");
    double *v = stage.Write(values);
    stage.For(values.size(), VOLT_LAMBDA(std::size_t i) { v[i] += 1.0; });
    report.Check("device_feature_runs", values[999] == 2.0);
    return report.Finish();
}
