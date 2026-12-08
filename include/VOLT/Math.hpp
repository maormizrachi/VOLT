/*! \file Math.hpp
  \brief Math that runs on the host and the device. The host versions are the standard ones, so results match
  plain C++ bit for bit (Min and Max keep std::min/std::max's handling of NaN and signed zeros).
*/
#ifndef VOLT_MATH_HPP
#define VOLT_MATH_HPP

#include "VOLT/detail/Abi.hpp"

#include <cmath>
#include <limits>
#include "VOLT/Macros.hpp"

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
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
VOLT_INLINE_FUNCTION double Sqrt(double x) { return ::sqrt(x); }
VOLT_INLINE_FUNCTION double Cbrt(double x) { return ::cbrt(x); }
VOLT_INLINE_FUNCTION double Exp(double x) { return ::exp(x); }
VOLT_INLINE_FUNCTION double Expm1(double x) { return ::expm1(x); }
VOLT_INLINE_FUNCTION double Log(double x) { return ::log(x); }
VOLT_INLINE_FUNCTION double Log10(double x) { return ::log10(x); }
VOLT_INLINE_FUNCTION double Pow(double x, double y) { return ::pow(x, y); }
VOLT_INLINE_FUNCTION double Floor(double x) { return ::floor(x); }
VOLT_INLINE_FUNCTION double Ceil(double x) { return ::ceil(x); }
VOLT_INLINE_FUNCTION double Fmod(double x, double y) { return ::fmod(x, y); }
VOLT_INLINE_FUNCTION double Sin(double x) { return ::sin(x); }
VOLT_INLINE_FUNCTION double Cos(double x) { return ::cos(x); }
VOLT_INLINE_FUNCTION double Atan2(double y, double x) { return ::atan2(y, x); }
VOLT_INLINE_FUNCTION double Fma(double x, double y, double z) { return ::fma(x, y, z); }
VOLT_INLINE_FUNCTION double CopySign(double x, double sign) { return ::copysign(x, sign); }
#ifdef VOLT_DEVICE_CODE
VOLT_INLINE_FUNCTION bool IsFinite(double x) { return ::isfinite(x); }
VOLT_INLINE_FUNCTION bool IsNan(double x) { return ::isnan(x); }
#else
inline bool IsFinite(double x) { return std::isfinite(x); }
inline bool IsNan(double x) { return std::isnan(x); }
#endif

//! \brief std::numeric_limits<T>::max() and friends, usable on the device
template<typename T>
VOLT_INLINE_FUNCTION constexpr T Largest() { return std::numeric_limits<T>::max(); }
template<typename T>
VOLT_INLINE_FUNCTION constexpr T Lowest() { return std::numeric_limits<T>::lowest(); }
template<typename T>
VOLT_INLINE_FUNCTION constexpr T Smallest() { return std::numeric_limits<T>::min(); }
template<typename T>
VOLT_INLINE_FUNCTION constexpr T Infinity() { return std::numeric_limits<T>::infinity(); }
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_MATH_HPP
