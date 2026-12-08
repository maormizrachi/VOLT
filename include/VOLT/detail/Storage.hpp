/*! \file Storage.hpp
  \brief The data of a VOLT::vector: a std::vector on the host and, when the device has memory of its own, a copy
  there, with which of the two is newest. Loops get a pointer to the copy where they run; a pointer for writing
  makes the other copy stale, and the next access on the other side brings the data over.
*/
#ifndef VOLT_DETAIL_STORAGE_HPP
#define VOLT_DETAIL_STORAGE_HPP

#include "VOLT/detail/Abi.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>
#include "VOLT/Config.hpp"
#include "VOLT/Initialize.hpp"
#ifdef VOLT_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
namespace detail
{
//! \brief Where a loop's data lives: the host's memory, or the memory of Kokkos' default execution space
enum class Space
{
    Host,
    Device
};

inline Space SpaceOf(Backend backend)
{
    return backend == Backend::Device ? Space::Device : Space::Host;
}

//! \brief Whether the device has memory of its own (otherwise device loops use the host's arrays directly)
#ifdef VOLT_WITH_KOKKOS
inline constexpr bool separateDevice = not Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace,
                                                                       Kokkos::HostSpace>::accessible;
using DeviceMemorySpace = Kokkos::DefaultExecutionSpace::memory_space;
#else
inline constexpr bool separateDevice = false;
#endif

//! \brief Whether VOLT_TRACE is set: every copy between host and device is printed to stderr
inline bool Tracing()
{
    static const bool tracing = [] {
        const char *value = std::getenv("VOLT_TRACE");
        return value != nullptr and *value != '\0' and *value != '0';
    }();
    return tracing;
}

//! \brief The loop being prepared on this thread, named in VOLT_TRACE's messages
struct LoopSite
{
    const char *file = nullptr;
    int line = 0;
};

inline LoopSite &CurrentSite()
{
    static thread_local LoopSite site;
    return site;
}

template<typename T>
class Storage
{
public:
    Storage() = default;
    explicit Storage(std::vector<T> &&host) : host_(std::move(host)) {}
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;

    //! \brief The host copy, current, for reading
    const std::vector<T> &HostRead()
    {
        this->SyncToHost();
        return this->host_;
    }

    //! \brief The host copy, current, for writing (the device copy becomes stale)
    std::vector<T> &HostWrite()
    {
        this->SyncToHost();
        this->deviceCurrent_ = false;
        return this->host_;
    }

    //! \brief The host copy as it is (no synchronization): its size is always current
    const std::vector<T> &HostAsIs() const
    {
        return this->host_;
    }

    //! \brief A pointer for a loop running in `space`; for writing, the other copy becomes stale
    T *Access(Space space, bool write)
    {
        if(space == Space::Device and separateDevice)
        {
            this->SyncToDevice();
            if(write)
                this->hostCurrent_ = false;
            return this->DevicePointer();
        }
        this->SyncToHost();
        if(write)
            this->deviceCurrent_ = false;
        return this->host_.data();
    }

private:
    void SyncToHost()
    {
        if constexpr(separateDevice)
        {
            if(this->hostCurrent_)
                return;
            std::lock_guard<std::mutex> guard(this->lock_);
            if(this->hostCurrent_)
                return;
#ifdef VOLT_WITH_KOKKOS
            Trace("device -> host");
            Kokkos::deep_copy(HostView(this->host_.data(), this->host_.size()),
                              Kokkos::subview(this->device_, std::make_pair(std::size_t(0), this->host_.size())));
#endif
            this->hostCurrent_ = true;
        }
    }

    void SyncToDevice()
    {
        if constexpr(separateDevice)
        {
            static_assert(std::is_trivially_copyable_v<T>,
                          "VOLT::vector: data used on a device with memory of its own must be trivially copyable");
            std::lock_guard<std::mutex> guard(this->lock_);
#ifdef VOLT_WITH_KOKKOS
            if(this->device_.extent(0) < this->host_.size())
            {
                Initialize();
                this->device_ = DeviceView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "VOLT::vector"),
                                           this->host_.size());
                this->deviceCurrent_ = false;
            }
            if(not this->deviceCurrent_)
            {
                Trace("host -> device");
                Kokkos::deep_copy(Kokkos::subview(this->device_, std::make_pair(std::size_t(0), this->host_.size())),
                                  HostView(this->host_.data(), this->host_.size()));
                this->deviceCurrent_ = true;
            }
#endif
        }
    }

    void Trace(const char *direction) const
    {
        if(Tracing())
        {
            const LoopSite &site = CurrentSite();
            std::fprintf(stderr, "VOLT: %s %zu bytes for %s:%d\n", direction, this->host_.size() * sizeof(T),
                         site.file != nullptr ? site.file : "host access", site.line);
        }
    }

#ifdef VOLT_WITH_KOKKOS
    using HostView = Kokkos::View<T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DeviceView = Kokkos::View<T *, DeviceMemorySpace>;

    T *DevicePointer()
    {
        return this->device_.data();
    }

    DeviceView device_;
#else
    T *DevicePointer()
    {
        return this->host_.data();
    }
#endif

    std::vector<T> host_;
    bool hostCurrent_ = true;    // the host copy has the newest data
    bool deviceCurrent_ = false; // the device copy has the newest data (with a separate device)
    std::mutex lock_;
};
} // namespace detail
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_DETAIL_STORAGE_HPP
