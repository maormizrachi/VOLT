/*! \file Stage.hpp
  \brief Loops that run serially, on the host's threads or on the device, as their feature is configured
  (Config.hpp). A stage is one feature's loops in a row; it checks out each vector a loop uses, in one of three ways:

    VOLT::Stage stage("solver.fluxes");
    const double *density = stage.Read(cells.density); // the loop reads it
    double *flux = stage.Write(faces.flux);              // the loop reads and writes it
    double *rate = stage.Overwrite(faces.rate);          // the loop writes it anew: its old elements are dropped
    const double dt = this->dt_;                         // members go to locals first
    stage.For(faces.size(), VOLT_LAMBDA(std::size_t f) { flux[f] = dt * density[f]; rate[f] = flux[f] / dt; });

  Each gives a pointer to the elements where the stage runs. Read uploads them only if the device's copy is stale;
  Write also marks the host's copy stale; Overwrite moves nothing (the loop must write every element that is read
  later). The pointers stay valid while the vectors are not touched on the host or resized. On the device, loops
  are queued on one stream and run in order, and the host goes on; host access to a vector a loop wrote waits for
  it (and brings the elements back), and so do reductions.

  A loop body must compile for the device: VOLT_INLINE_FUNCTION functions, no allocation, virtual calls, I/O or
  throw. Reductions and prefix sums are deterministic on the host: fixed blocks joined in order, so the result does
  not depend on the number of threads.

  A stage started inside a parallel loop (a loop per thread subdomain, say) runs serially on its thread.
*/
#ifndef VOLT_STAGE_HPP
#define VOLT_STAGE_HPP

#include "VOLT/detail/Abi.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "VOLT/Atomic.hpp"
#include "VOLT/Config.hpp"
#include "VOLT/HostParallelFor.hpp"
#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"
#include "VOLT/Vector.hpp"
#include "VOLT/detail/Runtime.hpp"
#ifdef VOLT_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace VOLT
{
//! \brief A value and the item it came from (MaxLoc)
template<typename T, typename Index = std::size_t>
struct ValueLocation
{
    T value;
    Index index;

    //! \brief Keeps (other, otherIndex) if other is larger, or equal with a lower index
    VOLT_INLINE_FUNCTION void KeepMax(T other, Index otherIndex)
    {
        if(this->value < other or (not(other < this->value) and otherIndex < this->index))
        {
            this->value = other;
            this->index = otherIndex;
        }
    }
};

namespace detail
{
inline namespace VOLT_ABI_NAMESPACE
{
//! \brief The size of the fixed blocks of host reductions and prefix sums
inline constexpr std::size_t hostBlock = 4096;

// Reducers: the identity, joining two partial results, and adding item i (body(i) is its value)
template<typename T>
struct SumReducer
{
    using value_type = T;
    VOLT_INLINE_FUNCTION static T Identity() { return T(); }
    VOLT_INLINE_FUNCTION static void Join(T &into, const T &value) { into += value; }
    template<typename Body>
    VOLT_INLINE_FUNCTION static void Add(T &into, const Body &body, std::size_t i) { into += body(i); }
};

template<typename T>
struct MaxLocReducer
{
    using value_type = ValueLocation<T>;
    VOLT_INLINE_FUNCTION static value_type Identity() { return value_type{Lowest<T>(), Largest<std::size_t>()}; }
    VOLT_INLINE_FUNCTION static void Join(value_type &into, const value_type &value) { into.KeepMax(value.value, value.index); }
    template<typename Body>
    VOLT_INLINE_FUNCTION static void Add(value_type &into, const Body &body, std::size_t i) { into.KeepMax(body(i), i); }
};

//! \brief Stage::Fill's loop body
template<typename T>
struct FillBody
{
    T *values;
    T value;
    VOLT_INLINE_FUNCTION void operator()(std::size_t i) const { this->values[i] = this->value; }
};

//! \brief One fixed block of a host reduction (a class rather than a lambda: it holds the caller's lambda, whose
//! type may have internal linkage)
template<typename Reducer, typename Body>
struct HostBlockReduce
{
    const Body &body;
    typename Reducer::value_type *partials;
    std::size_t n;

    void operator()(std::size_t block) const
    {
        const std::size_t last = std::min(this->n, (block + 1) * hostBlock);
        typename Reducer::value_type partial = Reducer::Identity();
        for(std::size_t i = block * hostBlock; i < last; ++i)
            Reducer::Add(partial, this->body, i);
        this->partials[block] = partial;
    }
};

#ifdef VOLT_WITH_KOKKOS
//! \brief A loop on the device: on Kokkos' default instance, so other Kokkos code stays ordered with VOLT's loops
using DevicePolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>;

template<typename Reducer, typename Body>
struct DeviceReduce
{
    using value_type = typename Reducer::value_type;
    Body body;

    KOKKOS_FUNCTION void operator()(const std::size_t i, value_type &partial) const { Reducer::Add(partial, this->body, i); }
    KOKKOS_FUNCTION void join(value_type &into, const value_type &value) const { Reducer::Join(into, value); }
    KOKKOS_FUNCTION void init(value_type &value) const { value = Reducer::Identity(); }
};

template<typename T>
struct DeviceScan
{
    T *values;

    KOKKOS_FUNCTION void operator()(const std::size_t i, T &partial, const bool final) const
    {
        const T value = this->values[i];
        if(final)
            this->values[i] = partial;
        partial += value;
    }
};
#endif
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace detail
inline namespace VOLT_ABI_NAMESPACE
{

class Stage
{
public:
    explicit Stage(std::string_view feature = {}, const char *file = __builtin_FILE(), int line = __builtin_LINE()) :
        execution_(detail::Effective(feature, false)),
        label_(std::string(feature.empty() ? "default" : feature) + "@" + (file != nullptr ? file : "?") + ":" +
               std::to_string(line))
    {
        if(this->OnDevice())
        {
            detail::StartRuntime();
            if(detail::RuntimeSeparateDevice() != bool(VOLT_SEPARATE_DEVICE))
                throw std::logic_error("VOLT: VOLT_SEPARATE_DEVICE disagrees with the runtime: build every file "
                                       "that uses VOLT with the definitions of VOLT::volt_host");
        }
    }

    Stage(const Stage &) = delete;
    Stage &operator=(const Stage &) = delete;

    Backend backend() const { return this->execution_.backend; }
    bool OnDevice() const { return this->execution_.backend == Backend::Device; }
    //! \brief The host threads the loops run on (1 when serial or on the device)
    int Threads() const { return this->execution_.backend == Backend::OpenMP ? this->execution_.threads : 1; }
    const std::string &Label() const { return this->label_; }

    //! \brief The elements of `values` where the stage runs, for reading (nullptr when empty)
    template<typename T>
    const T *Read(const vector<T> &values)
    {
        return detail::VectorAccess::ForLoop(values, this->OnDevice(), detail::Use::Read);
    }

    //! \brief The elements of `values` where the stage runs, for reading and writing
    template<typename T>
    T *Write(vector<T> &values)
    {
        return detail::VectorAccess::ForLoop(values, this->OnDevice(), detail::Use::Write);
    }

    /*! \brief The elements of `values` where the stage runs, for a loop that writes them anew: the old elements are
      dropped, not moved (the size stays). Every element read afterwards must be written first. */
    template<typename T>
    T *Overwrite(vector<T> &values)
    {
        return detail::VectorAccess::ForLoop(values, this->OnDevice(), detail::Use::Replace);
    }

    //! \brief Runs body(i) for i in [0, n); on the device it is queued and the host goes on (see Sched)
    template<typename Body>
    void For(std::size_t n, const Body &body, Sched sched = Sched::Static)
    {
        if(n == 0)
            return;
#ifdef VOLT_WITH_KOKKOS
        if(this->OnDevice())
        {
            Kokkos::parallel_for(this->label_, detail::DevicePolicy(0, n), body);
            return;
        }
#endif
        detail::RunHost(this->execution_, n, body, sched);
    }

    //! \brief Sets every element of `values` to `value` where the stage runs (the old elements are not copied there)
    template<typename T>
    void Fill(vector<T> &values, const T &value)
    {
        this->For(values.size(), detail::FillBody<T>{this->Overwrite(values), value});
    }

    //! \brief The sum of body(i) over [0, n)
    template<typename T, typename Body>
    T Sum(std::size_t n, const Body &body)
    {
        return this->Reduce<detail::SumReducer<T>>(n, body);
    }

    //! \brief The largest body(i) and its item (the lowest such item)
    template<typename T, typename Body>
    ValueLocation<T> MaxLoc(std::size_t n, const Body &body)
    {
        return this->Reduce<detail::MaxLocReducer<T>>(n, body);
    }

    /*! \brief Replaces values[i] by the sum of values[0..i) (an exclusive prefix sum) for i in [0, count), all of
      them by default; returns the sum of those values. Typical use: counts per item become where each item writes
      (offsets, compaction). A count below the size scans a reused buffer without resizing it. */
    template<typename T>
    T ExclusiveScan(vector<T> &values, std::size_t count = std::size_t(-1))
    {
        const std::size_t n = std::min(count, values.size());
        if(n == 0)
            return T();
        T *data = this->Write(values);
#ifdef VOLT_WITH_KOKKOS
        if(this->OnDevice())
        {
            T total = T();
            Kokkos::parallel_scan(this->label_, detail::DevicePolicy(0, n), detail::DeviceScan<T>{data}, total);
            return total;
        }
#endif
        const std::size_t blocks = (n + detail::hostBlock - 1) / detail::hostBlock;
        std::vector<T> sums(blocks, T());
        detail::RunHost(this->execution_, blocks, [&](std::size_t block) {
            const std::size_t last = std::min(n, (block + 1) * detail::hostBlock);
            T sum = T();
            for(std::size_t i = block * detail::hostBlock; i < last; ++i)
                sum += data[i];
            sums[block] = sum;
        });
        T total = T();
        for(T &sum : sums)
        {
            const T value = sum;
            sum = total;
            total += value;
        }
        detail::RunHost(this->execution_, blocks, [&](std::size_t block) {
            const std::size_t last = std::min(n, (block + 1) * detail::hostBlock);
            T running = sums[block];
            for(std::size_t i = block * detail::hostBlock; i < last; ++i)
            {
                const T value = data[i];
                data[i] = running;
                running += value;
            }
        });
        return total;
    }

    //! \brief Waits for the loops queued on the device (nothing on the host)
    void Fence()
    {
        if(this->OnDevice())
            detail::FenceDevice(this->label_.c_str());
    }

private:
    template<typename Reducer, typename Body>
    typename Reducer::value_type Reduce(std::size_t n, const Body &body)
    {
        using Value = typename Reducer::value_type;
        Value result = Reducer::Identity();
        if(n == 0)
            return result;
#ifdef VOLT_WITH_KOKKOS
        if(this->OnDevice())
        {
            Kokkos::parallel_reduce(this->label_, detail::DevicePolicy(0, n),
                                    detail::DeviceReduce<Reducer, Body>{body}, result);
            return result;
        }
#endif
        const std::size_t blocks = (n + detail::hostBlock - 1) / detail::hostBlock;
        std::vector<Value> partials(blocks, Reducer::Identity());
        detail::RunHost(this->execution_, blocks, detail::HostBlockReduce<Reducer, Body>{body, partials.data(), n});
        for(const Value &partial : partials)
            Reducer::Join(result, partial);
        return result;
    }

    Execution execution_;
    std::string label_;
};
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_STAGE_HPP
