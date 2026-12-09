/*! \file Atomic.hpp
  \brief Atomic updates of one value, for loops whose items write the same element (counters, tallies). On the
  device they are Kokkos' atomics; on the host, the compiler's atomic builtins (whatever Kokkos' host backend is).
*/
#ifndef VOLT_ATOMIC_HPP
#define VOLT_ATOMIC_HPP

#include "VOLT/detail/Abi.hpp"

#include <type_traits>
#include "VOLT/Macros.hpp"
#if defined(VOLT_WITH_KOKKOS) && defined(VOLT_DEVICE_CODE)
#include <Kokkos_Atomic.hpp>
#define VOLT_DETAIL_DEVICE_ATOMICS 1
#endif

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
//! \brief *target += value, atomically
template<typename T>
VOLT_INLINE_FUNCTION void AtomicAdd(T *target, T value)
{
#ifdef VOLT_DETAIL_DEVICE_ATOMICS
    Kokkos::atomic_add(target, value);
#else
    if constexpr(std::is_integral_v<T>)
    {
        __atomic_fetch_add(target, value, __ATOMIC_RELAXED);
    }
    else
    {
        T expected, desired;
        __atomic_load(target, &expected, __ATOMIC_RELAXED);
        do
        {
            desired = expected + value;
        } while(not __atomic_compare_exchange(target, &expected, &desired, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    }
#endif
}

//! \brief *target += value, atomically; returns the old value
template<typename T>
VOLT_INLINE_FUNCTION T AtomicFetchAdd(T *target, T value)
{
#ifdef VOLT_DETAIL_DEVICE_ATOMICS
    return Kokkos::atomic_fetch_add(target, value);
#else
    static_assert(std::is_integral_v<T>, "VOLT::AtomicFetchAdd: integral types only");
    return __atomic_fetch_add(target, value, __ATOMIC_RELAXED);
#endif
}

//! \brief *target |= value, atomically; returns the old value
template<typename T>
VOLT_INLINE_FUNCTION T AtomicFetchOr(T *target, T value)
{
    static_assert(std::is_integral_v<T>, "VOLT::AtomicFetchOr: integral types only");
#ifdef VOLT_DETAIL_DEVICE_ATOMICS
    return Kokkos::atomic_fetch_or(target, value);
#else
    return __atomic_fetch_or(target, value, __ATOMIC_RELAXED);
#endif
}

//! \brief *target = min(*target, value), atomically; returns the old value
template<typename T>
VOLT_INLINE_FUNCTION T AtomicFetchMin(T *target, T value)
{
#ifdef VOLT_DETAIL_DEVICE_ATOMICS
    return Kokkos::atomic_fetch_min(target, value);
#else
    T expected;
    __atomic_load(target, &expected, __ATOMIC_RELAXED);
    while(value < expected and
          not __atomic_compare_exchange(target, &expected, &value, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
    {
    }
    return expected;
#endif
}

//! \brief *target = max(*target, value), atomically; returns the old value
template<typename T>
VOLT_INLINE_FUNCTION T AtomicFetchMax(T *target, T value)
{
#ifdef VOLT_DETAIL_DEVICE_ATOMICS
    return Kokkos::atomic_fetch_max(target, value);
#else
    T expected;
    __atomic_load(target, &expected, __ATOMIC_RELAXED);
    while(expected < value and
          not __atomic_compare_exchange(target, &expected, &value, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
    {
    }
    return expected;
#endif
}
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_ATOMIC_HPP
