// Configuration: VOLT_CONFIG is read on first use; Configure and SetExecution replace it; unknown features use their
// nearest configured parent, then the default feature; malformed files throw.
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

int main()
{
    Report report;
    {
        std::ofstream file("volt_config_test.conf");
        file << "# feature backend threads gpus\n"
                "default      serial 1 0\n"
                "solver.fluxes   openmp 3 0   # a comment\n"
                "\n"
                "solver.particles gpu 0 1\n";
    }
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

    VOLT::ConfigureFromString("default openmp 2 0\n");
    report.Check("configure_replaces_default", VOLT::GetExecution("anything").backend == VOLT::Backend::OpenMP);

    bool badBackend = false;
    try
    {
        VOLT::ConfigureFromString("x warp 1 0\n");
    }
    catch(const std::invalid_argument &)
    {
        badBackend = true;
    }
    report.Check("bad_backend_throws", badBackend);

    bool badLine = false;
    try
    {
        VOLT::ConfigureFromString("x openmp 1\n");
    }
    catch(const std::runtime_error &)
    {
        badLine = true;
    }
    report.Check("bad_line_throws", badLine);

    bool missing = false;
    try
    {
        VOLT::Configure("no_such_file.conf");
    }
    catch(const std::runtime_error &)
    {
        missing = true;
    }
    report.Check("missing_file_throws", missing);

    // Loops run whatever the feature's backend (a device without Kokkos runs on the host's threads)
    VOLT::SetExecution("solver.particles", VOLT::Backend::Device);
    VOLT::vector<double> values(1000, 1.0);
    VOLT::Stage stage("solver.particles");
    auto v = stage.Write(values);
    stage.For(values.size(), VOLT_LAMBDA(std::size_t i) { v[i] += 1.0; });
    report.Check("device_feature_runs", values[999] == 2.0);
    return report.Finish();
}
