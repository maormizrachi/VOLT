/*! \file HostParallelFor.hpp
  \brief Host loops: VOLT::HostParallelFor runs a plain lambda (capturing by reference, std::vector and all) on the
  host's threads (OpenMP), or as a plain loop: when its feature is configured serial, without OpenMP, or inside another
  parallel loop. A feature configured for the device runs on the host's threads.
  It is never compiled for the device, so files that only have host loops need no device compiler. An exception
  thrown by an item is rethrown after the loop: the one of the lowest item.

  A loop started inside a parallel loop (a loop per thread subdomain, say) runs serially on its thread.
*/
#ifndef VOLT_HOST_PARALLEL_FOR_HPP
#define VOLT_HOST_PARALLEL_FOR_HPP

#include "VOLT/detail/Abi.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string_view>
#include "VOLT/Config.hpp"
#include "VOLT/Macros.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace VOLT
{
/*! \brief How the items of a loop's host threads are handed out, as OpenMP's schedules: Static (each thread a fixed
  share, the default: the same items each time, for memory locality) or Dynamic (threads take a few items at a time as
  they finish, for items of very different costs, such as particles of different path lengths). The device ignores
  it. */
enum class Sched
{
    Static,
    Dynamic
};

/*! \brief The index of the host thread that runs the calling loop item, below its loop's thread count: 0 outside a
  parallel loop, in a serial loop and on the device. For work kept per thread (with the device's items, use atomics). */
VOLT_INLINE_FUNCTION int ThreadIndex()
{
#if defined(_OPENMP) && !defined(VOLT_DEVICE_CODE)
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline namespace VOLT_ABI_NAMESPACE
{
//! \brief Whether these files were compiled with VOLT's OpenMP backend
constexpr bool HasOpenMP()
{
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

//! \brief Whether these files were compiled with Kokkos (the Device backend)
constexpr bool HasKokkos()
{
#ifdef VOLT_WITH_KOKKOS
    return true;
#else
    return false;
#endif
}

} // inline namespace VOLT_ABI_NAMESPACE
namespace detail
{
inline namespace VOLT_ABI_NAMESPACE
{
//! \brief Whether this thread is inside a parallel loop (then a loop it starts runs serially)
inline bool InParallel()
{
#ifdef _OPENMP
    return omp_in_parallel() != 0;
#else
    return false;
#endif
}

//! \brief The execution a loop of `feature` actually gets (what these files have, inside a parallel loop or not)
inline Execution Effective(std::string_view feature, bool hostOnly)
{
    if(InParallel())
        return Execution{Backend::Serial, 1, 0};
    Execution execution = GetExecution(feature);
    if(execution.backend == Backend::Device and (hostOnly or not HasKokkos()))
        execution.backend = Backend::OpenMP;
    if(execution.backend == Backend::OpenMP and not HasOpenMP())
        execution.backend = Backend::Serial;
    if(execution.backend == Backend::OpenMP)
    {
#ifdef _OPENMP
        if(execution.threads <= 0)
            execution.threads = omp_get_max_threads();
#endif
        if(execution.threads <= 1)
            execution.backend = Backend::Serial;
    }
    if(execution.backend == Backend::Serial)
        execution.threads = 1;
    return execution;
}

//! \brief Runs body(i) for i in [0, n) serially or on `execution.threads` threads, handed out as `sched` says
template<typename Body>
void RunHost(const Execution &execution, std::size_t n, const Body &body, Sched sched = Sched::Static)
{
#ifdef _OPENMP
    if(execution.backend == Backend::OpenMP)
    {
        const std::int64_t count = static_cast<std::int64_t>(n);
        if(sched == Sched::Dynamic)
        {
#pragma omp parallel for schedule(dynamic, 4) num_threads(execution.threads)
            for(std::int64_t i = 0; i < count; ++i)
                body(static_cast<std::size_t>(i));
            return;
        }
#pragma omp parallel for schedule(static) num_threads(execution.threads)
        for(std::int64_t i = 0; i < count; ++i)
            body(static_cast<std::size_t>(i));
        return;
    }
#endif
    (void)execution;
    (void)sched;
    for(std::size_t i = 0; i < n; ++i)
        body(i);
}
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace detail
inline namespace VOLT_ABI_NAMESPACE
{

/*! \brief The number of host threads the loops of `feature` run on here (1 when serial or inside a parallel loop;
  the device's features report their host fallback). For work split per thread, such as one part per thread. */
inline int Threads(std::string_view feature = {})
{
    return detail::Effective(feature, true).threads;
}

/*! \brief Runs body(i) for i in [0, n) serially or on the host's threads, as `feature` is configured (a feature
  configured for the device runs on the host's threads). With parallel false (a body that is not thread safe), the
  loop is serial whatever the feature; sched hands out the items as in Stage::For. */
template<typename Body>
void HostParallelFor(std::string_view feature, std::size_t n, const Body &body, bool parallel = true,
             Sched sched = Sched::Static)
{
    const Execution execution = parallel ? detail::Effective(feature, true) : Execution{Backend::Serial, 1, 0};
    if(execution.backend == Backend::Serial)
    {
        for(std::size_t i = 0; i < n; ++i)
            body(i);
        return;
    }
    std::mutex lock;
    std::size_t failed = n;
    std::exception_ptr error;
    detail::RunHost(execution, n, [&](std::size_t i) {
        try
        {
            body(i);
        }
        catch(...)
        {
            std::lock_guard<std::mutex> guard(lock);
            if(i < failed)
            {
                failed = i;
                error = std::current_exception();
            }
        }
    }, sched);
    if(error)
        std::rethrow_exception(error);
}

//! \brief VOLT::HostParallelFor of the default feature
template<typename Body>
void HostParallelFor(std::size_t n, const Body &body, bool parallel = true)
{
    HostParallelFor(std::string_view(), n, body, parallel);
}
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_HOST_PARALLEL_FOR_HPP
