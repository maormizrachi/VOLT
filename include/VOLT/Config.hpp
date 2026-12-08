/*! \file Config.hpp
  \brief Where each feature's loops run. A feature is a plain string ("solver.fluxes"); the empty string is the
  default feature. The choice comes, in this order, from SetExecution/Configure calls, from the file named by the
  VOLT_CONFIG environment variable, or from the built-in default (OpenMP when VOLT has it, Serial otherwise; with
  OMP_NUM_THREADS threads, one thread when it is not set).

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

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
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

//! \brief Whether VOLT was built with its own OpenMP backend
constexpr bool HasOpenMP()
{
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

//! \brief Whether VOLT was built with Kokkos (the Device backend)
constexpr bool HasKokkos()
{
#ifdef VOLT_WITH_KOKKOS
    return true;
#else
    return false;
#endif
}

inline const char *BackendName(Backend backend)
{
    switch(backend)
    {
    case Backend::Serial:
        return "serial";
    case Backend::OpenMP:
        return "openmp";
    case Backend::Device:
        return "gpu";
    }
    return "unknown";
}

//! \brief Parses "serial", "openmp" or "gpu" (also "device")
inline Backend ParseBackend(std::string_view name)
{
    if(name == "serial")
        return Backend::Serial;
    if(name == "openmp")
        return Backend::OpenMP;
    if(name == "gpu" or name == "device")
        return Backend::Device;
    throw std::invalid_argument("VOLT: unknown backend '" + std::string(name) + "' (expected serial, openmp or gpu)");
}

namespace detail
{
/* The default when nothing names a feature: OpenMP when VOLT has it, Serial otherwise. Without OMP_NUM_THREADS it
   uses one thread: OpenMP would otherwise take every CPU a rank may use, and MPI ranks bound to a socket would
   oversubscribe the node. */
inline Execution BuiltinDefault()
{
    Execution execution;
    execution.backend = HasOpenMP() ? Backend::OpenMP : Backend::Serial;
    const char *threads = std::getenv("OMP_NUM_THREADS");
    execution.threads = (threads != nullptr and *threads != '\0') ? 0 : 1;
    return execution;
}

class Configuration
{
public:
    static Configuration &Instance()
    {
        static Configuration configuration;
        return configuration;
    }

    /* How `feature` runs. Loops ask for every launch, from many threads at once, so each thread keeps the answers
       it got (a thread uses few features), valid until the configuration changes. */
    Execution Get(std::string_view feature)
    {
        struct Cached
        {
            std::string feature;
            unsigned generation;
            Execution execution;
        };
        static thread_local std::vector<Cached> cache;
        const unsigned generation = this->generation_.load(std::memory_order_acquire);
        for(Cached &entry : cache)
        {
            if(entry.feature == feature)
            {
                if(entry.generation != generation)
                {
                    entry.execution = this->Lookup(feature);
                    entry.generation = generation;
                }
                return entry.execution;
            }
        }
        cache.push_back(Cached{std::string(feature), generation, this->Lookup(feature)});
        return cache.back().execution;
    }

    void Set(std::string_view feature, const Execution &execution)
    {
        std::lock_guard<std::mutex> guard(this->lock_);
        this->LoadEnvironment();
        this->features_[std::string(feature)] = execution;
        this->generation_.fetch_add(1, std::memory_order_release);
    }

    void Load(std::istream &in, const std::string &source)
    {
        std::lock_guard<std::mutex> guard(this->lock_);
        this->environmentLoaded_ = true; // an explicit configuration replaces VOLT_CONFIG
        this->Parse(in, source);
        this->generation_.fetch_add(1, std::memory_order_release);
    }

    //! \brief The largest thread count any feature asks for (0 when none does)
    int MaxThreads()
    {
        std::lock_guard<std::mutex> guard(this->lock_);
        this->LoadEnvironment();
        int threads = 0;
        for(const auto &entry : this->features_)
            threads = std::max(threads, entry.second.threads);
        return threads;
    }

private:
    Execution Lookup(std::string_view feature)
    {
        std::lock_guard<std::mutex> guard(this->lock_);
        this->LoadEnvironment();
        auto found = this->features_.find(std::string(feature));
        if(found != this->features_.end())
            return found->second;
        found = this->features_.find(std::string());
        return found != this->features_.end() ? found->second : BuiltinDefault();
    }

    void LoadEnvironment()
    {
        if(this->environmentLoaded_)
            return;
        this->environmentLoaded_ = true;
        const char *path = std::getenv("VOLT_CONFIG");
        if(path == nullptr or *path == '\0')
            return;
        std::ifstream file(path);
        if(not file)
            throw std::runtime_error(std::string("VOLT: cannot read VOLT_CONFIG file ") + path);
        this->Parse(file, path);
    }

    // Lines "feature backend threads gpus"; a named file that cannot be parsed throws, so a run never silently
    // ignores the execution it asked for
    void Parse(std::istream &in, const std::string &source)
    {
        std::string line;
        for(std::size_t number = 1; std::getline(in, line); ++number)
        {
            std::istringstream fields(line.substr(0, line.find('#')));
            std::string feature, backend, extra;
            if(not(fields >> feature))
                continue;
            Execution execution;
            if(not(fields >> backend >> execution.threads >> execution.gpus) or (fields >> extra))
                throw std::runtime_error(source + ":" + std::to_string(number) +
                                         ": expected 'feature backend threads gpus'");
            execution.backend = ParseBackend(backend);
            this->features_[feature == "default" ? std::string() : feature] = execution;
        }
    }

    std::mutex lock_;
    std::atomic<unsigned> generation_{0};
    bool environmentLoaded_ = false;
    std::unordered_map<std::string, Execution> features_;
};
} // namespace detail

//! \brief How `feature` runs ("" is the default feature)
inline Execution GetExecution(std::string_view feature = {})
{
    return detail::Configuration::Instance().Get(feature);
}

//! \brief Sets how `feature` runs ("" is the default feature). The backend may change at any time; with Kokkos,
//! the host thread pool keeps the size it started with.
inline void SetExecution(std::string_view feature, Backend backend, int threads = 0, int gpus = 0)
{
    detail::Configuration::Instance().Set(feature, Execution{backend, threads, gpus});
}

//! \brief Reads a configuration file (see the file's description); it replaces VOLT_CONFIG
inline void Configure(const std::string &path)
{
    std::ifstream file(path);
    if(not file)
        throw std::runtime_error("VOLT: cannot read configuration file " + path);
    detail::Configuration::Instance().Load(file, path);
}

//! \brief Reads a configuration from text in the file's format
inline void ConfigureFromString(const std::string &text)
{
    std::istringstream in(text);
    detail::Configuration::Instance().Load(in, "<string>");
}
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_CONFIG_HPP
