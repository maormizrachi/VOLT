/*! \file Abi.hpp
  \brief VOLT's configuration in its symbols. Every VOLT entity is in an inline namespace named after the backends
  the translation unit is compiled with, so files compiled with different settings never share (and silently replace)
  each other's VOLT functions at link time; the names in code stay VOLT::... A file compiled without the OpenMP flags
  of a VOLT built with OpenMP is an error: every target that includes VOLT, directly or through another library's
  headers, must link VOLT::volt.
*/
#ifndef VOLT_DETAIL_ABI_HPP
#define VOLT_DETAIL_ABI_HPP

#if defined(VOLT_OPENMP) && VOLT_OPENMP && !defined(_OPENMP)
#error "VOLT was configured with its OpenMP backend, but this file is compiled without OpenMP: link VOLT::volt to its target"
#endif

#if defined(_OPENMP) && defined(VOLT_WITH_KOKKOS)
#define VOLT_ABI_NAMESPACE openmp_kokkos
#elif defined(_OPENMP)
#define VOLT_ABI_NAMESPACE openmp
#elif defined(VOLT_WITH_KOKKOS)
#define VOLT_ABI_NAMESPACE kokkos
#else
#define VOLT_ABI_NAMESPACE serial
#endif

#endif // VOLT_DETAIL_ABI_HPP
