/*! \file Config.hpp
  \brief Where each feature's loops run. A feature is a plain string ("solver.fluxes"); the empty string is the
  default feature. The choice comes, in this order, from SetExecution/Configure calls, from the file named by the
  VOLT_CONFIG environment variable, or from the built-in default (OpenMP when VOLT has it, Serial otherwise; with
  OMP_NUM_THREADS threads, one thread when it is not set). Names form a hierarchy at their dots: a feature that is
  not configured runs as its nearest configured parent ("solver.fluxes.hllc" as "solver.fluxes", then "solver", then
  the default feature).

  The file has one line per feature (`#` starts a comment; `default` names the default feature):

      # feature        backend  threads  gpus
      default          openmp   8        0
      solver.fluxes    openmp   8        0
      solver.particles gpu      0        1

  threads is the number of host threads (0: OpenMP's own default); gpus is the number of GPUs per rank.
*/
#ifndef VOLT_CONFIG_HPP
#define VOLT_CONFIG_HPP

#include "VOLT/detail/Abi.hpp"

#include <string>
#include <string_view>

namespace VOLT
{
//! \brief Where a loop runs
enum class Backend
{
    Serial, //!< one item after another on the calling thread
    OpenMP, //!< the host's threads
    Device  //!< Kokkos' default execution space (a GPU; the host's threads with an OpenMP-only Kokkos)
};

//! \brief How a feature runs
struct Execution
{
    Backend backend = Backend::Serial;
    int threads = 0; //!< host threads; 0 is OpenMP's default (OMP_NUM_THREADS)
    int gpus = 0;    //!< GPUs per rank
};

//! \brief "serial", "openmp" or "gpu"
const char *BackendName(Backend backend);

//! \brief Parses "serial", "openmp" or "gpu" (also "device"); throws std::invalid_argument otherwise
Backend ParseBackend(std::string_view name);

//! \brief How `feature` runs ("" is the default feature), as configured for it or for its nearest parent
Execution GetExecution(std::string_view feature = {});

//! \brief Sets how `feature` runs ("" is the default feature). The backend may change at any time; with Kokkos,
//! the host thread pool keeps the size it started with.
void SetExecution(std::string_view feature, Backend backend, int threads = 0, int gpus = 0);

//! \brief Reads a configuration file (see the file's description); it replaces VOLT_CONFIG
void Configure(const std::string &path);

//! \brief Reads a configuration from text in the file's format
void ConfigureFromString(const std::string &text);

//! \brief The largest thread count any feature asks for (0 when none does)
int MaxThreads();
} // namespace VOLT

#endif // VOLT_CONFIG_HPP
