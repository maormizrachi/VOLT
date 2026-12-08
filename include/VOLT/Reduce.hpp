/*! \file Reduce.hpp
  \brief Reductions and prefix sums over [0, n), where their feature runs.

    const double total = VOLT::Reduce<VOLT::Sum<double>>(n, VOLT_LAMBDA(std::size_t i, double &sum) { sum += x[i]; });
    const auto dt = VOLT::Reduce<VOLT::MinLoc<double>>("solver.fluxes", n,
                                                       VOLT_LAMBDA(std::size_t i, VOLT::ValueLocation<double> &m)
                                                       { m.KeepMin(cellDt[i], i); });

  On the host (serially or on threads) the items are split in fixed blocks whose partial results are joined in
  order, so a reduction gives the same result for any number of threads, bit for bit. On the device the order is
  Kokkos'. MinLoc and MaxLoc keep the lowest index among equal values, so they are deterministic everywhere.
*/
#ifndef VOLT_REDUCE_HPP
#define VOLT_REDUCE_HPP

#include "VOLT/detail/Abi.hpp"

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <vector>
#include "VOLT/Loop.hpp"
#include "VOLT/Math.hpp"
#include "VOLT/Vector.hpp"

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
template<typename T>
struct Sum
{
    using value_type = T;
    VOLT_INLINE_FUNCTION static T Identity() { return T(); }
    VOLT_INLINE_FUNCTION static void Join(T &into, const T &value) { into += value; }
};

template<typename T>
struct Minimum
{
    using value_type = T;
    VOLT_INLINE_FUNCTION static T Identity() { return Largest<T>(); }
    VOLT_INLINE_FUNCTION static void Join(T &into, const T &value) { into = Min(into, value); }
};

template<typename T>
struct Maximum
{
    using value_type = T;
    VOLT_INLINE_FUNCTION static T Identity() { return Lowest<T>(); }
    VOLT_INLINE_FUNCTION static void Join(T &into, const T &value) { into = Max(into, value); }
};

//! \brief A value and the item it came from (MinLoc, MaxLoc)
template<typename T, typename Index = std::size_t>
struct ValueLocation
{
    T value;
    Index index;

    //! \brief Keeps (value, index) if value is smaller, or equal with a lower index
    VOLT_INLINE_FUNCTION void KeepMin(T other, Index otherIndex)
    {
        if(other < this->value or (not(this->value < other) and otherIndex < this->index))
        {
            this->value = other;
            this->index = otherIndex;
        }
    }

    //! \brief Keeps (value, index) if value is larger, or equal with a lower index
    VOLT_INLINE_FUNCTION void KeepMax(T other, Index otherIndex)
    {
        if(this->value < other or (not(other < this->value) and otherIndex < this->index))
        {
            this->value = other;
            this->index = otherIndex;
        }
    }
};

template<typename T, typename Index = std::size_t>
struct MinLoc
{
    using value_type = ValueLocation<T, Index>;
    VOLT_INLINE_FUNCTION static value_type Identity() { return value_type{Largest<T>(), Largest<Index>()}; }
    VOLT_INLINE_FUNCTION static void Join(value_type &into, const value_type &value) { into.KeepMin(value.value, value.index); }
};

template<typename T, typename Index = std::size_t>
struct MaxLoc
{
    using value_type = ValueLocation<T, Index>;
    VOLT_INLINE_FUNCTION static value_type Identity() { return value_type{Lowest<T>(), Largest<Index>()}; }
    VOLT_INLINE_FUNCTION static void Join(value_type &into, const value_type &value) { into.KeepMax(value.value, value.index); }
};

namespace detail
{
//! \brief The size of the fixed blocks of host reductions and scans
inline constexpr std::size_t hostBlock = 4096;

#ifdef VOLT_WITH_KOKKOS
template<typename Reducer, typename Lambda>
struct DeviceReduceFunctor
{
    using value_type = typename Reducer::value_type;

    mutable Lambda lambda;
    FailureCell *failure;

    KOKKOS_FUNCTION void operator()(const std::size_t i, value_type &partial) const
    {
        this->lambda(LoopContext{i, this->failure}, i, partial);
    }

    KOKKOS_FUNCTION void join(value_type &into, const value_type &value) const { Reducer::Join(into, value); }
    KOKKOS_FUNCTION void init(value_type &value) const { value = Reducer::Identity(); }
};
#endif

template<typename Reducer, typename Lambda>
typename Reducer::value_type RunReduce(std::string_view feature, std::size_t n, const CapturedKernel<Lambda> &kernel,
                                       const char *file, int line)
{
    using Value = typename Reducer::value_type;
    const Execution execution = Effective(feature, false);
    Value result = Reducer::Identity();
    if(n == 0)
        return result;
    Lambda lambda = Resolve(kernel.lambda, execution.backend, file, line);
    if(execution.backend == Backend::Device)
    {
#ifdef VOLT_WITH_KOKKOS
        Initialize();
        FailureCell *cell = DeviceFailureCell();
        SetDeviceFailure(cell, noFailure);
        Kokkos::parallel_reduce(SiteName(file, line),
                                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, n),
                                DeviceReduceFunctor<Reducer, Lambda>{lambda, cell}, result);
        ThrowIfFailed(GetDeviceFailure(cell), file, line);
        return result;
#endif
    }
    const std::size_t blocks = (n + hostBlock - 1) / hostBlock;
    std::vector<Value> partials(blocks, Reducer::Identity());
    FailureCell failure = noFailure;
    RunHost(execution, blocks,
            [&](std::size_t block) {
                const std::size_t last = std::min(n, (block + 1) * hostBlock);
                for(std::size_t i = block * hostBlock; i < last; ++i)
                    lambda(LoopContext{i, &failure}, i, partials[block]);
            },
            [&] { return failure != noFailure; });
    ThrowIfFailed(failure, file, line);
    for(const Value &partial : partials)
        Reducer::Join(result, partial);
    return result;
}
} // namespace detail

/*! \brief Reduces the VOLT_LAMBDA `kernel`, which takes (std::size_t i, Reducer::value_type &partial) and joins item
  i into partial, over [0, n), where `feature` runs. */
template<typename Reducer, typename Kernel>
typename Reducer::value_type Reduce(std::string_view feature, std::size_t n, const Kernel &kernel,
                                    const char *file = __builtin_FILE(), int line = __builtin_LINE())
{
    static_assert(detail::IsCapturedKernel<Kernel>::value, "VOLT::Reduce takes a VOLT_LAMBDA");
    return detail::RunReduce<Reducer>(feature, n, kernel, file, line);
}

//! \brief VOLT::Reduce of the default feature
template<typename Reducer, typename Kernel>
typename Reducer::value_type Reduce(std::size_t n, const Kernel &kernel, const char *file = __builtin_FILE(),
                                    int line = __builtin_LINE())
{
    return Reduce<Reducer>(std::string_view(), n, kernel, file, line);
}

/*! \brief Replaces values[i] by the sum of values[0..i) (an exclusive prefix sum) where `feature` runs; returns
  the sum of all values. Typical use: counts per item become where each item writes (offsets, compaction). */
template<typename T>
T ExclusiveScan(std::string_view feature, vector<T> &values, const char *file = __builtin_FILE(),
                int line = __builtin_LINE())
{
    const Execution execution = detail::Effective(feature, false);
    const std::size_t n = values.size();
    if(n == 0)
        return T();
    if(execution.backend == Backend::Device)
    {
#ifdef VOLT_WITH_KOKKOS
        Initialize();
        detail::ResolveScope scope(detail::Space::Device, file, line);
        T *data = detail::Access::Data(values, detail::Space::Device);
        T total = T();
        Kokkos::parallel_scan(
            detail::SiteName(file, line),
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, n),
            KOKKOS_LAMBDA(const std::size_t i, T &partial, const bool final) {
                const T value = data[i];
                if(final)
                    data[i] = partial;
                partial += value;
            },
            total);
        return total;
#endif
    }
    detail::ResolveScope scope(detail::Space::Host, file, line);
    T *data = detail::Access::Data(values, detail::Space::Host);
    const std::size_t blocks = (n + detail::hostBlock - 1) / detail::hostBlock;
    std::vector<T> sums(blocks, T());
    auto never = [] { return false; };
    detail::RunHost(execution, blocks,
                    [&](std::size_t block) {
                        const std::size_t last = std::min(n, (block + 1) * detail::hostBlock);
                        T sum = T();
                        for(std::size_t i = block * detail::hostBlock; i < last; ++i)
                            sum += data[i];
                        sums[block] = sum;
                    },
                    never);
    T total = T();
    for(T &sum : sums)
    {
        const T value = sum;
        sum = total;
        total += value;
    }
    detail::RunHost(execution, blocks,
                    [&](std::size_t block) {
                        const std::size_t last = std::min(n, (block + 1) * detail::hostBlock);
                        T running = sums[block];
                        for(std::size_t i = block * detail::hostBlock; i < last; ++i)
                        {
                            const T value = data[i];
                            data[i] = running;
                            running += value;
                        }
                    },
                    never);
    return total;
}

//! \brief VOLT::ExclusiveScan of the default feature
template<typename T>
T ExclusiveScan(vector<T> &values, const char *file = __builtin_FILE(), int line = __builtin_LINE())
{
    return ExclusiveScan(std::string_view(), values, file, line);
}
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_REDUCE_HPP
