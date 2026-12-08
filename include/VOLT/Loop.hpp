/*! \file Loop.hpp
  \brief Loops over [0, n) that run where their feature is configured to (see Config.hpp).

  - VOLT::For runs a VOLT_LAMBDA (or VOLT_FOR's body) serially, on the host's threads or on the device. Its body
    must compile for the device: VOLT_FUNCTION functions, no allocation, virtual calls, I/O or throw (use
    VOLT_REQUIRE).
  - VOLT::HostFor runs a plain lambda (capturing by reference, std::vector and all) serially or on the host's
    threads; it is never compiled for the device, and a feature configured for the device runs it on the host's
    threads. An exception thrown by an item is rethrown after the loop: the one of the lowest item.

  A loop started inside a parallel loop (a loop per thread subdomain, say) runs serially on its thread.
*/
#ifndef VOLT_LOOP_HPP
#define VOLT_LOOP_HPP

#include "VOLT/detail/Abi.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include "VOLT/Atomic.hpp"
#include "VOLT/Config.hpp"
#include "VOLT/Initialize.hpp"
#include "VOLT/Macros.hpp"
#include "VOLT/detail/Scope.hpp"
#include "VOLT/detail/Storage.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef VOLT_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
//! \brief Thrown after a loop where VOLT_REQUIRE failed: the failure of the lowest item
class LoopError : public std::runtime_error
{
public:
    LoopError(unsigned code, std::size_t index, const char *file, int line) :
        std::runtime_error(Message(code, index, file, line)), code_(code), index_(index)
    {
    }

    //! \brief The code given to VOLT_REQUIRE
    unsigned code() const { return this->code_; }
    //! \brief The item that failed (the lowest one that did)
    std::size_t index() const { return this->index_; }

private:
    static std::string Message(unsigned code, std::size_t index, const char *file, int line)
    {
        return "VOLT: loop at " + std::string(file != nullptr ? file : "?") + ":" + std::to_string(line) +
               " failed with code " + std::to_string(code) + " at item " + std::to_string(index);
    }

    unsigned code_;
    std::size_t index_;
};

namespace detail
{
// A failure is packed as (index << 16 | code), so the smallest packed value is the lowest failing item
using FailureCell = unsigned long long;
inline constexpr FailureCell noFailure = std::numeric_limits<FailureCell>::max();
} // namespace detail

//! \brief What a loop item knows about its loop: its index, and where to report a failure (see VOLT_REQUIRE)
struct LoopContext
{
    std::size_t index;
    detail::FailureCell *failure;

    VOLT_INLINE_FUNCTION void Fail(unsigned code) const
    {
        AtomicFetchMin(this->failure, (static_cast<detail::FailureCell>(this->index) << 16) | (code & 0xFFFFu));
    }
};

namespace detail
{
//! \brief A lambda built by VOLT_LAMBDA (VOLT::For accepts nothing else)
template<typename Lambda>
struct CapturedKernel
{
    Lambda lambda;
};

template<typename Lambda>
CapturedKernel<std::decay_t<Lambda>> operator->*(CaptureScope &&scope, Lambda &&lambda)
{
    scope.End();
    return CapturedKernel<std::decay_t<Lambda>>{std::forward<Lambda>(lambda)};
}

template<typename T>
struct IsCapturedKernel : std::false_type
{
};

template<typename Lambda>
struct IsCapturedKernel<CapturedKernel<Lambda>> : std::true_type
{
};

//! \brief Whether this thread is inside a parallel loop (then a loop it starts runs serially)
inline bool InParallel()
{
// Kokkos' host threads are OpenMP threads too (VOLT requires Kokkos' OpenMP or Serial host backend)
#ifdef _OPENMP
    return omp_in_parallel();
#else
    return false;
#endif
}

//! \brief The backend a loop of `feature` actually runs on (a loop inside a parallel loop does not look it up)
inline Execution Effective(std::string_view feature, bool hostOnly)
{
    if(InParallel())
        return Execution{Backend::Serial, 1, 0};
    Execution execution = GetExecution(feature);
    if(execution.backend == Backend::Device and (hostOnly or not HasKokkos()))
        execution.backend = HasOpenMP() ? Backend::OpenMP : Backend::Serial;
    if(execution.backend == Backend::OpenMP and not HasOpenMP())
        execution.backend = Backend::Serial;
    return execution;
}

inline int ThreadCount(const Execution &execution)
{
#ifdef _OPENMP
    return execution.threads > 0 ? execution.threads : omp_get_max_threads();
#else
    (void)execution;
    return 1;
#endif
}

//! \brief Records the exception of the lowest item of a host loop, and rethrows it after the loop
class LowestException
{
public:
    void Record(std::size_t index)
    {
        std::lock_guard<std::mutex> guard(this->lock_);
        if(index < this->index_)
        {
            this->index_ = index;
            this->error_ = std::current_exception();
        }
    }

    void Rethrow() const
    {
        if(this->error_)
            std::rethrow_exception(this->error_);
    }

private:
    std::mutex lock_;
    std::size_t index_ = std::numeric_limits<std::size_t>::max();
    std::exception_ptr error_;
};

//! \brief Runs body(i) for i in [0, n) on the host, serially or on threads; an exception is rethrown after
//! the loop (the lowest item's); `stop` ends a serial loop early
template<typename Body, typename Stop>
void RunHost(const Execution &execution, std::size_t n, const Body &body, const Stop &stop)
{
    if(execution.backend == Backend::OpenMP)
    {
#ifdef _OPENMP
        LowestException error;
        const std::int64_t count = static_cast<std::int64_t>(n);
#pragma omp parallel for schedule(static) num_threads(ThreadCount(execution))
        for(std::int64_t i = 0; i < count; ++i)
        {
            try
            {
                body(static_cast<std::size_t>(i));
            }
            catch(...)
            {
                error.Record(static_cast<std::size_t>(i));
            }
        }
        error.Rethrow();
        return;
#endif
    }
    for(std::size_t i = 0; i < n; ++i)
    {
        body(i);
        if(stop())
            return;
    }
}

#ifdef VOLT_WITH_KOKKOS
// Kokkos calls a functor through a const reference; a VOLT_LAMBDA is mutable (its vectors give writable elements)
template<typename Lambda>
struct DeviceFunctor
{
    mutable Lambda lambda;
    FailureCell *failure;

    KOKKOS_FUNCTION void operator()(const std::size_t i) const
    {
        this->lambda(LoopContext{i, this->failure}, i);
    }
};

//! \brief A failure cell in device memory, kept for the program (released before Kokkos is finalized)
inline FailureCell *DeviceFailureCell()
{
    if constexpr(not separateDevice)
    {
        static FailureCell cell = noFailure;
        return &cell;
    }
    else
    {
        static Kokkos::View<FailureCell, DeviceMemorySpace> *cell = [] {
            auto *view = new Kokkos::View<FailureCell, DeviceMemorySpace>("VOLT failure");
            Kokkos::push_finalize_hook([view] { delete view; });
            return view;
        }();
        return cell->data();
    }
}

inline void SetDeviceFailure(FailureCell *cell, FailureCell value)
{
    if constexpr(separateDevice)
        Kokkos::deep_copy(Kokkos::View<FailureCell, DeviceMemorySpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cell),
                          value);
    else
        *cell = value;
}

inline FailureCell GetDeviceFailure(FailureCell *cell)
{
    if constexpr(separateDevice)
    {
        FailureCell value = noFailure;
        Kokkos::deep_copy(value,
                          Kokkos::View<FailureCell, DeviceMemorySpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cell));
        return value;
    }
    else
    {
        return *cell;
    }
}
#endif

inline void ThrowIfFailed(FailureCell failure, const char *file, int line)
{
    if(failure != noFailure)
        throw LoopError(static_cast<unsigned>(failure & 0xFFFFu), static_cast<std::size_t>(failure >> 16), file, line);
}

inline std::string SiteName(const char *file, int line)
{
    return std::string(file != nullptr ? file : "VOLT") + ":" + std::to_string(line);
}

// Copies the lambda in a resolve scope: its vectors become handles to their data where the loop runs
template<typename Lambda>
Lambda Resolve(const Lambda &lambda, Backend backend, const char *file, int line)
{
    ResolveScope scope(SpaceOf(backend), file, line);
    return Lambda(lambda);
}

template<typename Lambda>
void RunFor(std::string_view feature, std::size_t n, const CapturedKernel<Lambda> &kernel, const char *file, int line)
{
    const Execution execution = Effective(feature, false);
    if(n == 0)
        return;
    Lambda lambda = Resolve(kernel.lambda, execution.backend, file, line);
    if(execution.backend == Backend::Device)
    {
#ifdef VOLT_WITH_KOKKOS
        Initialize();
        FailureCell *cell = DeviceFailureCell();
        SetDeviceFailure(cell, noFailure);
        Kokkos::parallel_for(SiteName(file, line),
                             Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, n),
                             DeviceFunctor<Lambda>{lambda, cell});
        Kokkos::fence("VOLT::For");
        ThrowIfFailed(GetDeviceFailure(cell), file, line);
        return;
#endif
    }
    FailureCell failure = noFailure;
    RunHost(execution, n, [&](std::size_t i) { lambda(LoopContext{i, &failure}, i); }, [&] { return failure != noFailure; });
    ThrowIfFailed(failure, file, line);
}

//! \brief The statement object of VOLT_FOR: it opens the capture scope, then runs the loop on its body
class ForStatement
{
public:
    ForStatement(std::string_view feature, std::size_t n, const char *file, int line) : feature_(feature), n_(n),
        file_(file), line_(line)
    {}

    template<typename Lambda>
    void operator->*(Lambda &&lambda)
    {
        this->scope_.End();
        const CapturedKernel<std::decay_t<Lambda>> kernel{std::forward<Lambda>(lambda)};
        RunFor(this->feature_, this->n_, kernel, this->file_, this->line_);
    }

private:
    CaptureScope scope_;
    std::string_view feature_;
    std::size_t n_;
    const char *file_;
    int line_;
};
} // namespace detail

/*! \brief Runs the VOLT_LAMBDA `kernel` for i in [0, n) where `feature` runs (serially, on the host's threads or on
  the device). Throws VOLT::LoopError if VOLT_REQUIRE failed. */
template<typename Kernel>
void For(std::string_view feature, std::size_t n, const Kernel &kernel, const char *file = __builtin_FILE(), int line = __builtin_LINE())
{
    static_assert(detail::IsCapturedKernel<Kernel>::value, "VOLT::For takes a VOLT_LAMBDA (a plain lambda would copy the vectors it captures)");
    detail::RunFor(feature, n, kernel, file, line);
}

//! \brief VOLT::For of the default feature
template<typename Kernel>
void For(std::size_t n, const Kernel &kernel, const char *file = __builtin_FILE(), int line = __builtin_LINE())
{
    For(std::string_view(), n, kernel, file, line);
}

/*! \brief The number of host threads the loops of `feature` run on here (1 when serial or inside a parallel loop;
  the device's features report their host fallback). For work split per thread, such as one part per thread. */
inline int Threads(std::string_view feature = {})
{
    const Execution execution = detail::Effective(feature, true);
    return execution.backend == Backend::OpenMP ? detail::ThreadCount(execution) : 1;
}

/*! \brief Runs body(i) for i in [0, n) serially or on the host's threads, as `feature` is configured (a feature
  configured for the device runs on the host's threads). body is a plain lambda; an exception it throws is
  rethrown after the loop (the lowest item's). With parallel false (a body that is not thread safe), the loop is
  serial whatever the feature. */
template<typename Body>
void HostFor(std::string_view feature, std::size_t n, const Body &body, bool parallel = true)
{
    Execution execution = detail::Effective(feature, true);
    if(not parallel)
    {
        execution.backend = Backend::Serial;
    }
    detail::RunHost(execution, n, body, [] { return false; });
}

//! \brief VOLT::HostFor of the default feature
template<typename Body>
void HostFor(std::size_t n, const Body &body, bool parallel = true)
{
    HostFor(std::string_view(), n, body, parallel);
}
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_LOOP_HPP
