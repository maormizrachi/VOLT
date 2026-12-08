/*! \file Event.hpp
  \brief Loops that return before they finish, to overlap the device's work with the host's (MPI progress, say).

    VOLT::Event done = VOLT::ForAsync("solver.particles", n, VOLT_LAMBDA(std::size_t i) { ... });
    while(not done.Ready())
        ProgressMessages();
    done.Wait(); // throws what the loop failed with

  On the host's backends the loop runs before ForAsync returns, and its event is ready at once. A vector the loop
  writes may be read on the host only after Wait (the host access brings it over and waits for the device).
*/
#ifndef VOLT_EVENT_HPP
#define VOLT_EVENT_HPP

#include "VOLT/detail/Abi.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include "VOLT/Loop.hpp"

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
namespace detail
{
#ifdef VOLT_WITH_KOKKOS
//! \brief Completion of work queued on Kokkos' default execution space (a CUDA/HIP event; a fence elsewhere)
class DeviceCompletion
{
public:
    explicit DeviceCompletion(const Kokkos::DefaultExecutionSpace &space)
    {
#if defined(KOKKOS_ENABLE_HIP)
        Check(hipEventCreateWithFlags(&this->event_, hipEventDisableTiming));
        Check(hipEventRecord(this->event_, space.hip_stream()));
#elif defined(KOKKOS_ENABLE_CUDA)
        Check(cudaEventCreateWithFlags(&this->event_, cudaEventDisableTiming));
        Check(cudaEventRecord(this->event_, space.cuda_stream()));
#else
        space.fence("VOLT::ForAsync");
#endif
    }

    DeviceCompletion(const DeviceCompletion &) = delete;
    DeviceCompletion &operator=(const DeviceCompletion &) = delete;

    ~DeviceCompletion()
    {
#if defined(KOKKOS_ENABLE_HIP)
        (void)hipEventDestroy(this->event_);
#elif defined(KOKKOS_ENABLE_CUDA)
        (void)cudaEventDestroy(this->event_);
#endif
    }

    bool Ready() const
    {
#if defined(KOKKOS_ENABLE_HIP)
        const hipError_t status = hipEventQuery(this->event_);
        if(status == hipErrorNotReady)
            return false;
        Check(status);
#elif defined(KOKKOS_ENABLE_CUDA)
        const cudaError_t status = cudaEventQuery(this->event_);
        if(status == cudaErrorNotReady)
            return false;
        Check(status);
#endif
        return true;
    }

    void Wait() const
    {
#if defined(KOKKOS_ENABLE_HIP)
        Check(hipEventSynchronize(this->event_));
#elif defined(KOKKOS_ENABLE_CUDA)
        Check(cudaEventSynchronize(this->event_));
#endif
    }

private:
#if defined(KOKKOS_ENABLE_HIP)
    static void Check(hipError_t status)
    {
        if(status != hipSuccess)
            throw std::runtime_error(std::string("VOLT: ") + hipGetErrorString(status));
    }
    hipEvent_t event_{};
#elif defined(KOKKOS_ENABLE_CUDA)
    static void Check(cudaError_t status)
    {
        if(status != cudaSuccess)
            throw std::runtime_error(std::string("VOLT: ") + cudaGetErrorString(status));
    }
    cudaEvent_t event_{};
#endif
};

//! \brief Failure cells for loops in flight, one per asynchronous loop (cell 0 belongs to the synchronous ones)
inline FailureCell *AsyncFailureCell()
{
    constexpr std::size_t cells = 256;
    static std::size_t next = 0;
    if constexpr(not separateDevice)
    {
        static FailureCell host[cells];
        return &host[(next++) % cells];
    }
    else
    {
        static Kokkos::View<FailureCell *, DeviceMemorySpace> *ring = [] {
            auto *view = new Kokkos::View<FailureCell *, DeviceMemorySpace>("VOLT async failures", cells);
            Kokkos::push_finalize_hook([view] { delete view; });
            return view;
        }();
        return ring->data() + (next++) % cells;
    }
}
#endif
} // namespace detail

namespace detail
{
struct EventAccess;
}

//! \brief The completion of an asynchronous loop
class Event
{
public:
    //! \brief A completed event
    Event() = default;

    //! \brief Whether the loop has finished (it never blocks)
    bool Ready() const
    {
#ifdef VOLT_WITH_KOKKOS
        if(this->device_)
            return this->device_->Ready();
#endif
        return true;
    }

    //! \brief Waits for the loop; throws what it failed with (VOLT::LoopError, or an exception of a host loop)
    void Wait()
    {
#ifdef VOLT_WITH_KOKKOS
        if(this->device_)
        {
            this->device_->Wait();
            this->device_.reset();
            detail::ThrowIfFailed(detail::GetDeviceFailure(this->failure_), this->file_, this->line_);
        }
#endif
        if(this->error_)
        {
            std::exception_ptr error = this->error_;
            this->error_ = nullptr;
            std::rethrow_exception(error);
        }
    }

private:
    friend struct detail::EventAccess;

    std::exception_ptr error_;
#ifdef VOLT_WITH_KOKKOS
    std::shared_ptr<detail::DeviceCompletion> device_;
    detail::FailureCell *failure_ = nullptr;
#endif
    const char *file_ = nullptr;
    int line_ = 0;
};

namespace detail
{
// Fills an event for ForAsync
struct EventAccess
{
    static void Site(Event &event, const char *file, int line)
    {
        event.file_ = file;
        event.line_ = line;
    }

    static void Error(Event &event, std::exception_ptr error)
    {
        event.error_ = error;
    }

#ifdef VOLT_WITH_KOKKOS
    static void Device(Event &event, std::shared_ptr<DeviceCompletion> device, FailureCell *failure)
    {
        event.device_ = std::move(device);
        event.failure_ = failure;
    }
#endif
};
} // namespace detail

//! \brief VOLT::For that returns at once on the device; its event says when it finished (see the file)
template<typename Kernel>
Event ForAsync(std::string_view feature, std::size_t n, const Kernel &kernel, const char *file = __builtin_FILE(),
               int line = __builtin_LINE())
{
    static_assert(detail::IsCapturedKernel<Kernel>::value, "VOLT::ForAsync takes a VOLT_LAMBDA");
    Event event;
    detail::EventAccess::Site(event, file, line);
    const Execution execution = detail::Effective(feature, false);
#ifdef VOLT_WITH_KOKKOS
    if(execution.backend == Backend::Device and n > 0)
    {
        Initialize();
        auto lambda = detail::Resolve(kernel.lambda, execution.backend, file, line);
        detail::FailureCell *failure = detail::AsyncFailureCell();
        detail::SetDeviceFailure(failure, detail::noFailure);
        const Kokkos::DefaultExecutionSpace space;
        Kokkos::parallel_for(detail::SiteName(file, line),
                             Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(space, 0, n),
                             detail::DeviceFunctor<decltype(lambda)>{lambda, failure});
        detail::EventAccess::Device(event, std::make_shared<detail::DeviceCompletion>(space), failure);
        return event;
    }
#endif
    (void)execution;
    try
    {
        detail::RunFor(feature, n, kernel, file, line);
    }
    catch(...)
    {
        detail::EventAccess::Error(event, std::current_exception());
    }
    return event;
}

//! \brief VOLT::ForAsync of the default feature
template<typename Kernel>
Event ForAsync(std::size_t n, const Kernel &kernel, const char *file = __builtin_FILE(), int line = __builtin_LINE())
{
    return ForAsync(std::string_view(), n, kernel, file, line);
}
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_EVENT_HPP
