/*! \file Math.hpp
  \brief Math that runs on the host and the device. The host versions are the C library's, so results match plain
  C++ bit for bit (Min and Max keep std::min/std::max's handling of NaN and signed zeros). IsFinite and IsNan look at
  the bits, so they stay right under -ffast-math and --use_fast_math.
*/
#ifndef VOLT_MATH_HPP
#define VOLT_MATH_HPP

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include "VOLT/Macros.hpp"

namespace VOLT
{
template<typename T>
VOLT_INLINE_FUNCTION T Min(T a, T b)
{
    return (b < a) ? b : a;
}

template<typename T>
VOLT_INLINE_FUNCTION T Max(T a, T b)
{
    return (a < b) ? b : a;
}

template<typename T>
VOLT_INLINE_FUNCTION T Clamp(T value, T low, T high)
{
    return Min(Max(value, low), high);
}

VOLT_INLINE_FUNCTION double Abs(double x) { return ::fabs(x); }
VOLT_INLINE_FUNCTION float Abs(float x) { return ::fabsf(x); }
VOLT_INLINE_FUNCTION int Abs(int x) { return x < 0 ? -x : x; }
VOLT_INLINE_FUNCTION long Abs(long x) { return x < 0 ? -x : x; }
VOLT_INLINE_FUNCTION long long Abs(long long x) { return x < 0 ? -x : x; }
VOLT_INLINE_FUNCTION double Sqrt(double x) { return ::sqrt(x); }
VOLT_INLINE_FUNCTION float Sqrt(float x) { return ::sqrtf(x); }
VOLT_INLINE_FUNCTION double Cbrt(double x) { return ::cbrt(x); }
VOLT_INLINE_FUNCTION double Exp(double x) { return ::exp(x); }
VOLT_INLINE_FUNCTION float Exp(float x) { return ::expf(x); }
VOLT_INLINE_FUNCTION double Expm1(double x) { return ::expm1(x); }
VOLT_INLINE_FUNCTION double Log1p(double x) { return ::log1p(x); }
VOLT_INLINE_FUNCTION double Log(double x) { return ::log(x); }
VOLT_INLINE_FUNCTION float Log(float x) { return ::logf(x); }
VOLT_INLINE_FUNCTION double Log10(double x) { return ::log10(x); }
VOLT_INLINE_FUNCTION double Pow(double x, double y) { return ::pow(x, y); }
VOLT_INLINE_FUNCTION float Pow(float x, float y) { return ::powf(x, y); }
VOLT_INLINE_FUNCTION double Floor(double x) { return ::floor(x); }
VOLT_INLINE_FUNCTION double Ceil(double x) { return ::ceil(x); }
VOLT_INLINE_FUNCTION double Fmod(double x, double y) { return ::fmod(x, y); }
VOLT_INLINE_FUNCTION double NextAfter(double from, double to) { return ::nextafter(from, to); }
VOLT_INLINE_FUNCTION double Sin(double x) { return ::sin(x); }
VOLT_INLINE_FUNCTION double Cos(double x) { return ::cos(x); }
VOLT_INLINE_FUNCTION double Atan2(double y, double x) { return ::atan2(y, x); }
VOLT_INLINE_FUNCTION double Fma(double x, double y, double z) { return ::fma(x, y, z); }
VOLT_INLINE_FUNCTION double CopySign(double x, double sign) { return ::copysign(x, sign); }

namespace detail
{
// std::memcpy is host-only under HIP; the compiler's builtin works on the device and needs no header
#ifdef VOLT_DEVICE_CODE
#define VOLT_DETAIL_MEMCPY __builtin_memcpy
#else
#define VOLT_DETAIL_MEMCPY std::memcpy
#endif

VOLT_INLINE_FUNCTION std::uint64_t Bits(double x)
{
    std::uint64_t bits;
    VOLT_DETAIL_MEMCPY(&bits, &x, sizeof(bits));
    return bits;
}

VOLT_INLINE_FUNCTION std::uint32_t Bits(float x)
{
    std::uint32_t bits;
    VOLT_DETAIL_MEMCPY(&bits, &x, sizeof(bits));
    return bits;
}
#undef VOLT_DETAIL_MEMCPY
} // namespace detail

// A value is finite when its exponent is not all ones; it is NaN when, besides, its mantissa is not zero
VOLT_INLINE_FUNCTION bool IsFinite(double x) { return (detail::Bits(x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull; }
VOLT_INLINE_FUNCTION bool IsFinite(float x) { return (detail::Bits(x) & 0x7F800000u) != 0x7F800000u; }
VOLT_INLINE_FUNCTION bool IsNan(double x) { return (detail::Bits(x) & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull; }
VOLT_INLINE_FUNCTION bool IsNan(float x) { return (detail::Bits(x) & 0x7FFFFFFFu) > 0x7F800000u; }

/*! \brief std::numeric_limits<T>::max(), lowest(), min() and infinity(), usable on the device without nvcc's
  --expt-relaxed-constexpr (constants from <cfloat> and <climits> for the arithmetic types). */
template<typename T>
VOLT_INLINE_FUNCTION constexpr T Largest()
{
    if constexpr(std::is_same_v<T, double>)
        return DBL_MAX;
    else if constexpr(std::is_same_v<T, float>)
        return FLT_MAX;
    else if constexpr(std::is_integral_v<T> and std::is_signed_v<T>)
        return T(~(std::make_unsigned_t<T>(1) << (sizeof(T) * CHAR_BIT - 1)));
    else if constexpr(std::is_integral_v<T>)
        return T(~T(0));
    else
        return std::numeric_limits<T>::max();
}

template<typename T>
VOLT_INLINE_FUNCTION constexpr T Lowest()
{
    if constexpr(std::is_same_v<T, double>)
        return -DBL_MAX;
    else if constexpr(std::is_same_v<T, float>)
        return -FLT_MAX;
    else if constexpr(std::is_integral_v<T> and std::is_signed_v<T>)
        return T(-Largest<T>() - 1);
    else if constexpr(std::is_integral_v<T>)
        return T(0);
    else
        return std::numeric_limits<T>::lowest();
}

template<typename T>
VOLT_INLINE_FUNCTION constexpr T Smallest()
{
    if constexpr(std::is_same_v<T, double>)
        return DBL_MIN;
    else if constexpr(std::is_same_v<T, float>)
        return FLT_MIN;
    else if constexpr(std::is_integral_v<T>)
        return Lowest<T>();
    else
        return std::numeric_limits<T>::min();
}

template<typename T>
VOLT_INLINE_FUNCTION constexpr T Infinity()
{
    static_assert(std::is_floating_point_v<T>, "VOLT::Infinity: floating-point types only");
    return T(HUGE_VAL);
}
} // namespace VOLT

#endif // VOLT_MATH_HPP
