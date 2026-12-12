/*! \file Runtime.cpp
  \brief VOLT's compiled part: the configuration, Kokkos' lifetime, the device streams, memory, copies and events,
  and the device side of VOLT::vector. It is the only file outside the loop headers that includes Kokkos.
*/
#include "VOLT/Config.hpp"
#include "VOLT/Finalize.hpp"
#include "VOLT/Vector.hpp"
#include "VOLT/detail/Runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef VOLT_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace VOLT
{
// ---------------------------------------------------------------------------------------------------------------
// Configuration
namespace
{
/* The default when nothing names a feature: OpenMP when VOLT has it, Serial otherwise. Without OMP_NUM_THREADS it
   uses one thread: OpenMP would otherwise take every CPU a rank may use, and MPI ranks bound to a socket would
   oversubscribe the node. */
Execution BuiltinDefault()
{
    Execution execution;
#ifdef _OPENMP
    execution.backend = Backend::OpenMP;
#else
    execution.backend = Backend::Serial;
#endif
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

    /* How `feature` runs. Loops ask at every stage, from many threads at once, so each thread keeps the answers it
       got (a thread uses few features), valid until the configuration changes. */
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
        if(cache.size() >= 64) // a program that makes up feature names: keep the cache small
            cache.clear();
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
    // The feature's own setting, else its nearest configured parent's ("a.b.c", "a.b", "a", then the default)
    Execution Lookup(std::string_view feature)
    {
        std::lock_guard<std::mutex> guard(this->lock_);
        this->LoadEnvironment();
        std::string name(feature);
        while(true)
        {
            const auto found = this->features_.find(name);
            if(found != this->features_.end())
                return found->second;
            if(name.empty())
                return BuiltinDefault();
            const std::size_t dot = name.rfind('.');
            name.resize(dot == std::string::npos ? 0 : dot);
        }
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
} // namespace

const char *BackendName(Backend backend)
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

Backend ParseBackend(std::string_view name)
{
    if(name == "serial")
        return Backend::Serial;
    if(name == "openmp")
        return Backend::OpenMP;
    if(name == "gpu" or name == "device")
        return Backend::Device;
    throw std::invalid_argument("VOLT: unknown backend '" + std::string(name) + "' (expected serial, openmp or gpu)");
}

Execution GetExecution(std::string_view feature)
{
    return Configuration::Instance().Get(feature);
}

void SetExecution(std::string_view feature, Backend backend, int threads, int gpus)
{
    Configuration::Instance().Set(feature, Execution{backend, threads, gpus});
}

void Configure(const std::string &path)
{
    std::ifstream file(path);
    if(not file)
        throw std::runtime_error("VOLT: cannot read configuration file " + path);
    Configuration::Instance().Load(file, path);
}

void ConfigureFromString(const std::string &text)
{
    std::istringstream in(text);
    Configuration::Instance().Load(in, "<string>");
}

int MaxThreads()
{
    return Configuration::Instance().MaxThreads();
}

// ---------------------------------------------------------------------------------------------------------------
// Kokkos' lifetime and the streams
namespace detail
{
namespace
{
#ifdef VOLT_WITH_KOKKOS
using DeviceSpace = Kokkos::DefaultExecutionSpace;
using DeviceMemory = DeviceSpace::memory_space;
constexpr bool separateDevice = not Kokkos::SpaceAccessibility<Kokkos::HostSpace, DeviceMemory>::accessible;
#ifdef KOKKOS_HAS_SHARED_HOST_PINNED_SPACE
using PinnedMemory = Kokkos::SharedHostPinnedSpace;
#else
using PinnedMemory = Kokkos::HostSpace;
#endif

//! \brief The two streams: Compute is Kokkos' default instance (other Kokkos code stays ordered with VOLT's loops);
//! Copy is a partition of it (its own stream) where the device has its own memory
struct Streams
{
    DeviceSpace compute;
    DeviceSpace copy;
};

Streams *streams = nullptr;
std::mutex streamsLock;

Streams &GetStreams()
{
    StartRuntime();
    std::lock_guard<std::mutex> guard(streamsLock);
    if(streams == nullptr)
    {
        DeviceSpace compute;
        if constexpr(separateDevice)
        {
            auto parts = Kokkos::Experimental::partition_space(compute, 1, 1);
            streams = new Streams{compute, parts[1]};
        }
        else
        {
            streams = new Streams{compute, compute};
        }
        // The instances must go before Kokkos does
        Kokkos::push_finalize_hook([] {
            std::lock_guard<std::mutex> lock(streamsLock);
            delete streams;
            streams = nullptr;
        });
    }
    return *streams;
}

DeviceSpace &Space(Stream stream)
{
    Streams &all = GetStreams();
    return stream == Stream::Compute ? all.compute : all.copy;
}

bool KokkosAlive()
{
    return Kokkos::is_initialized() and not Kokkos::is_finalized();
}
#else
constexpr bool separateDevice = false;
#endif

/* Starts Kokkos (unless someone did) and finalizes it at exit if it did. A function-local static: Kokkos registers
   its execution spaces from its own static initializers, and the device runtime registers its exit handlers while
   this constructor runs, so this destructor runs before them, while the device runtime is still usable. */
class KokkosOwner
{
public:
    static KokkosOwner &Instance()
    {
        static KokkosOwner instance;
        return instance;
    }

    static std::atomic<bool> &Created()
    {
        static std::atomic<bool> created{false};
        return created;
    }

    void Finalize()
    {
#ifdef VOLT_WITH_KOKKOS
        if(this->startedHere_ and KokkosAlive())
            Kokkos::finalize();
#endif
        this->startedHere_ = false;
    }

    KokkosOwner(const KokkosOwner &) = delete;
    KokkosOwner &operator=(const KokkosOwner &) = delete;

    ~KokkosOwner() { this->Finalize(); }

private:
    KokkosOwner()
    {
        Created() = true;
#ifdef VOLT_WITH_KOKKOS
        if(Kokkos::is_finalized())
            throw std::logic_error("VOLT: Kokkos was finalized and cannot start again");
        if(not Kokkos::is_initialized())
        {
            // The host pool is as large as the largest thread count a feature asks for; each rank uses the GPU of
            // its rank on the node
            Kokkos::InitializationSettings settings;
            const int threads = VOLT::MaxThreads();
            if(threads > 0)
                settings.set_num_threads(threads);
            settings.set_map_device_id_by("mpi_rank");
            Kokkos::initialize(settings);
            this->startedHere_ = true;
        }
#endif
    }

    bool startedHere_ = false;
};

// Copy statistics and VOLT_TRACE
std::atomic<std::size_t> uploads{0}, downloads{0}, uploadBytes{0}, downloadBytes{0};

bool Trace()
{
    static const bool trace = [] {
        const char *value = std::getenv("VOLT_TRACE");
        return value != nullptr and *value != '\0' and *value != '0';
    }();
    return trace;
}
} // namespace

bool RuntimeHasKokkos()
{
#ifdef VOLT_WITH_KOKKOS
    return true;
#else
    return false;
#endif
}

bool RuntimeSeparateDevice()
{
    return separateDevice;
}

void StartRuntime()
{
    KokkosOwner::Instance();
}

// ---------------------------------------------------------------------------------------------------------------
// Memory
void *AllocateHost(std::size_t bytes, bool pinned)
{
    if(bytes == 0)
        return nullptr;
#ifdef VOLT_WITH_KOKKOS
    if(pinned and separateDevice)
    {
        StartRuntime();
        return Kokkos::kokkos_malloc<PinnedMemory>("VOLT::vector pinned", bytes);
    }
#endif
    (void)pinned;
    return ::operator new(bytes, std::align_val_t(64)); // not touched: the first loop that writes places the pages
}

void FreeHost(void *pointer, bool pinned)
{
    if(pointer == nullptr)
        return;
#ifdef VOLT_WITH_KOKKOS
    if(pinned and separateDevice)
    {
        if(KokkosAlive())
            Kokkos::kokkos_free<PinnedMemory>(pointer);
        return;
    }
#endif
    (void)pinned;
    ::operator delete(pointer, std::align_val_t(64));
}

void *AllocateDevice(std::size_t bytes)
{
#ifdef VOLT_WITH_KOKKOS
    if(bytes == 0)
        return nullptr;
    StartRuntime();
    return Kokkos::kokkos_malloc<DeviceMemory>("VOLT::vector", bytes);
#else
    (void)bytes;
    throw std::logic_error("VOLT: device memory without Kokkos");
#endif
}

void FreeDevice(void *pointer)
{
#ifdef VOLT_WITH_KOKKOS
    if(pointer == nullptr or not KokkosAlive())
        return;
    Space(Stream::Compute).fence("VOLT::FreeDevice");
    Space(Stream::Copy).fence("VOLT::FreeDevice");
    Kokkos::kokkos_free<DeviceMemory>(pointer);
#else
    (void)pointer;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Copies and events
void CopyToDevice(void *device, const void *host, std::size_t bytes, Stream stream)
{
    uploads.fetch_add(1, std::memory_order_relaxed);
    uploadBytes.fetch_add(bytes, std::memory_order_relaxed);
    if(Trace())
        std::fprintf(stderr, "VOLT: upload %zu bytes (%s stream)\n", bytes, stream == Stream::Compute ? "compute" : "copy");
#ifdef VOLT_WITH_KOKKOS
    Kokkos::View<char *, DeviceMemory, Kokkos::MemoryTraits<Kokkos::Unmanaged>> to(static_cast<char *>(device), bytes);
    Kokkos::View<const char *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> from(
        static_cast<const char *>(host), bytes);
    Kokkos::deep_copy(Space(stream), to, from);
#else
    (void)device;
    (void)host;
#endif
}

void CopyToHost(void *host, const void *device, std::size_t bytes, Stream stream)
{
    downloads.fetch_add(1, std::memory_order_relaxed);
    downloadBytes.fetch_add(bytes, std::memory_order_relaxed);
    if(Trace())
        std::fprintf(stderr, "VOLT: download %zu bytes (%s stream)\n", bytes, stream == Stream::Compute ? "compute" : "copy");
#ifdef VOLT_WITH_KOKKOS
    Kokkos::View<char *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> to(static_cast<char *>(host), bytes);
    Kokkos::View<const char *, DeviceMemory, Kokkos::MemoryTraits<Kokkos::Unmanaged>> from(
        static_cast<const char *>(device), bytes);
    Kokkos::deep_copy(Space(stream), to, from);
#else
    (void)host;
    (void)device;
#endif
}

void CopyOnDevice(void *to, const void *from, std::size_t bytes, Stream stream)
{
    if(Trace())
        std::fprintf(stderr, "VOLT: device copy %zu bytes\n", bytes);
#ifdef VOLT_WITH_KOKKOS
    Kokkos::View<char *, DeviceMemory, Kokkos::MemoryTraits<Kokkos::Unmanaged>> target(static_cast<char *>(to), bytes);
    Kokkos::View<const char *, DeviceMemory, Kokkos::MemoryTraits<Kokkos::Unmanaged>> source(
        static_cast<const char *>(from), bytes);
    Kokkos::deep_copy(Space(stream), target, source);
#else
    (void)to;
    (void)from;
    (void)bytes;
    (void)stream;
#endif
}

void FenceStream(Stream stream, const char *label)
{
#ifdef VOLT_WITH_KOKKOS
    if(KokkosAlive())
        Space(stream).fence(label != nullptr ? label : "VOLT");
#else
    (void)stream;
    (void)label;
#endif
}

CopyCounts Copies()
{
    return CopyCounts{uploads.load(), downloads.load(), uploadBytes.load(), downloadBytes.load()};
}

#if defined(VOLT_WITH_KOKKOS) && (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP))
#if defined(KOKKOS_ENABLE_CUDA)
using NativeEvent = cudaEvent_t;
#define VOLT_GPU(name) cuda##name
#define VOLT_GPU_STREAM(space) (space).cuda_stream()
#else
using NativeEvent = hipEvent_t;
#define VOLT_GPU(name) hip##name
#define VOLT_GPU_STREAM(space) (space).hip_stream()
#endif

namespace
{
template<typename Status>
void Check(Status status, const char *what)
{
    if(status != VOLT_GPU(Success))
        throw std::runtime_error(std::string("VOLT: ") + what + ": " + VOLT_GPU(GetErrorString)(status));
}
} // namespace

void *RecordEvent(Stream stream)
{
    NativeEvent event;
    Check(VOLT_GPU(EventCreateWithFlags)(&event, VOLT_GPU(EventDisableTiming)), "event create");
    Check(VOLT_GPU(EventRecord)(event, VOLT_GPU_STREAM(Space(stream))), "event record");
    return static_cast<void *>(event);
}

void StreamWaitEvent(Stream stream, void *event)
{
    if(event != nullptr)
        Check(VOLT_GPU(StreamWaitEvent)(VOLT_GPU_STREAM(Space(stream)), static_cast<NativeEvent>(event), 0),
              "stream wait");
}

bool EventReady(void *event)
{
    if(event == nullptr)
        return true;
    const auto status = VOLT_GPU(EventQuery)(static_cast<NativeEvent>(event));
    if(status == VOLT_GPU(ErrorNotReady))
        return false;
    Check(status, "event query");
    return true;
}

void WaitEvent(void *event)
{
    if(event != nullptr)
        Check(VOLT_GPU(EventSynchronize)(static_cast<NativeEvent>(event)), "event wait");
}

void DestroyEvent(void *event)
{
    if(event != nullptr)
        (void)VOLT_GPU(EventDestroy)(static_cast<NativeEvent>(event));
}
#undef VOLT_GPU
#undef VOLT_GPU_STREAM
#else
// No device streams: the work is done when the call returns, so every event is complete
void *RecordEvent(Stream stream)
{
#ifdef VOLT_WITH_KOKKOS
    Space(stream).fence("VOLT::RecordEvent");
#else
    (void)stream;
#endif
    return nullptr;
}
void StreamWaitEvent(Stream, void *) {}
bool EventReady(void *) { return true; }
void WaitEvent(void *) {}
void DestroyEvent(void *) {}
#endif

void *ExecutionSpace(Stream stream)
{
#ifdef VOLT_WITH_KOKKOS
    return &Space(stream);
#else
    (void)stream;
    return nullptr;
#endif
}

void PushRegion(const char *name)
{
#ifdef VOLT_WITH_KOKKOS
    Kokkos::Profiling::pushRegion(name);
#else
    (void)name;
#endif
}

void PopRegion()
{
#ifdef VOLT_WITH_KOKKOS
    Kokkos::Profiling::popRegion();
#endif
}

bool RegionsActive()
{
#ifdef VOLT_WITH_KOKKOS
    return KokkosAlive();
#else
    return false;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// The device side of VOLT::vector
DeviceCopy::~DeviceCopy()
{
    WaitEvent(this->busyEvent);
    DestroyEvent(this->busyEvent);
    FreeDevice(this->device);
}

// The state's bits change only under the lock; the host's accesses read them without it (Vector.hpp)
namespace
{
void SetBits(State &state, unsigned char set, unsigned char unset)
{
    state.store(static_cast<unsigned char>((state.load(std::memory_order_relaxed) | set) & ~unset),
                std::memory_order_release);
}
} // namespace

void DeviceCopy::WaitBusyLocked(State &state)
{
    if(this->busyEvent != nullptr)
    {
        WaitEvent(this->busyEvent);
        DestroyEvent(this->busyEvent);
        this->busyEvent = nullptr;
    }
    SetBits(state, 0, HostBusy);
}

void DeviceCopy::ForHost(State &state, void *host, std::size_t bytes, bool write)
{
    std::lock_guard<std::mutex> guard(this->lock);
    this->WaitBusyLocked(state);
    if((state.load(std::memory_order_relaxed) & HostStale) and bytes > 0)
    {
        CopyToHost(host, this->device, bytes, Stream::Compute);
        FenceStream(Stream::Compute, "VOLT::vector to host");
    }
    SetBits(state, 0, HostStale | Undefined | (write ? DeviceCurrent : 0));
}

void DeviceCopy::SetUndefined(State &state)
{
    std::lock_guard<std::mutex> guard(this->lock);
    this->WaitBusyLocked(state);
    SetBits(state, Undefined, HostStale | DeviceCurrent);
}

void DeviceCopy::ForHostReplace(State &state)
{
    std::lock_guard<std::mutex> guard(this->lock);
    this->WaitBusyLocked(state);
    SetBits(state, 0, HostStale | Undefined | DeviceCurrent);
}

void DeviceCopy::WaitHostIdle(State &state)
{
    if(state.load(std::memory_order_acquire) & HostBusy)
    {
        std::lock_guard<std::mutex> guard(this->lock);
        this->WaitBusyLocked(state);
    }
}

void DeviceCopy::EnsureDeviceLocked(State &state, std::size_t bytes)
{
    if(bytes <= this->deviceBytes)
        return;
    // Free first: the old and the new buffer never take device memory together
    FreeDevice(this->device);
    this->device = nullptr;
    this->deviceBytes = 0;
    SetBits(state, 0, DeviceCurrent);
    const std::size_t capacity = bytes + bytes / 8;
    this->device = AllocateDevice(capacity);
    this->deviceBytes = capacity;
}

void DeviceCopy::Grow(std::size_t keptBytes, std::size_t bytes)
{
    std::lock_guard<std::mutex> guard(this->lock);
    if(bytes <= this->deviceBytes)
        return;
    const std::size_t capacity = bytes + bytes / 8;
    void *fresh = AllocateDevice(capacity);
    CopyOnDevice(fresh, this->device, keptBytes, Stream::Compute); // after the loops that wrote them
    FreeDevice(this->device); // waits for the copy
    this->device = fresh;
    this->deviceBytes = capacity;
}

void *DeviceCopy::ForDevice(State &state, const void *host, std::size_t bytes, Use use, bool pinned)
{
    std::lock_guard<std::mutex> guard(this->lock);
    this->EnsureDeviceLocked(state, bytes);
    const unsigned char current = state.load(std::memory_order_relaxed);
    if(use != Use::Replace and not(current & (DeviceCurrent | Undefined)))
    {
        this->WaitBusyLocked(state);
        CopyToDevice(this->device, host, bytes, Stream::Compute);
        if(pinned) // the copy reads the host's elements after this returns: host writes wait for it
        {
            this->busyEvent = RecordEvent(Stream::Compute);
            SetBits(state, this->busyEvent != nullptr ? HostBusy : 0, 0);
        }
    }
    SetBits(state, DeviceCurrent | (use != Use::Read ? HostStale : 0), Undefined);
    return this->device;
}

Event DeviceCopy::CopyRangeToHost(State &state, void *host, std::size_t offset, std::size_t bytes)
{
    std::lock_guard<std::mutex> guard(this->lock);
    if(not(state.load(std::memory_order_relaxed) & HostStale) or this->device == nullptr)
        return Event();
    // After the loops queued so far (they write what is copied); later loops overlap it
    void *loops = RecordEvent(Stream::Compute);
    StreamWaitEvent(Stream::Copy, loops);
    DestroyEvent(loops);
    CopyToHost(static_cast<char *>(host) + offset, static_cast<const char *>(this->device) + offset, bytes,
               Stream::Copy);
    // The copy stream is in order, so this event also covers earlier copies of the host's elements
    DestroyEvent(this->busyEvent);
    this->busyEvent = RecordEvent(Stream::Copy);
    SetBits(state, this->busyEvent != nullptr ? HostBusy : 0, HostStale);
    return Event::Record(Stream::Copy);
}

Event DeviceCopy::CopyRangeToDevice(State &state, const void *host, std::size_t offset, std::size_t bytes,
                                    std::size_t totalBytes)
{
    std::lock_guard<std::mutex> guard(this->lock);
    this->EnsureDeviceLocked(state, totalBytes);
    CopyToDevice(static_cast<char *>(this->device) + offset, static_cast<const char *>(host) + offset, bytes,
                 Stream::Copy);
    void *copied = RecordEvent(Stream::Copy);
    StreamWaitEvent(Stream::Compute, copied); // loops queued from now on see the elements
    DestroyEvent(this->busyEvent);
    this->busyEvent = copied;
    SetBits(state, DeviceCurrent | (this->busyEvent != nullptr ? HostBusy : 0), Undefined);
    return Event::Record(Stream::Copy);
}
} // namespace detail

void Finalize()
{
    if(detail::KokkosOwner::Created())
        detail::KokkosOwner::Instance().Finalize();
}
} // namespace VOLT
