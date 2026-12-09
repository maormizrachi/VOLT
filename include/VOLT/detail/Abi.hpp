/*! \file Abi.hpp
  \brief VOLT's configuration in the symbols of what depends on it. The loops (Stage.hpp, HostParallelFor.hpp) and the
  atomics are in an inline namespace named after the backends the translation unit is compiled with, so files
  compiled with different settings never share (and silently replace) each other's loops at link time; the names in
  code stay VOLT::... Everything else (VOLT::vector, Span, Event, the configuration) has one layout and one meaning
  in every file, so a host-only file compiled without Kokkos can pass a VOLT::vector to a file that runs it on the
  device.

  A file compiled without the OpenMP flags of a VOLT built with OpenMP is an error: every target that includes VOLT,
  directly or through another library's headers, links VOLT::volt_host or VOLT::volt.
*/
#ifndef VOLT_DETAIL_ABI_HPP
#define VOLT_DETAIL_ABI_HPP

#if defined(VOLT_OPENMP) && VOLT_OPENMP && !defined(_OPENMP)
#error "VOLT was configured with its OpenMP backend, but this file is compiled without OpenMP: link VOLT::volt_host or VOLT::volt to its target"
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

/* Whether the device has its own memory (CUDA, HIP, SYCL), so a VOLT::vector keeps a second copy there. It is one
   value for the whole build (CMake gives it to every target that uses VOLT), so host-only files agree with the
   files that run loops on the device. */
#ifndef VOLT_SEPARATE_DEVICE
#define VOLT_SEPARATE_DEVICE 0
#endif

#endif // VOLT_DETAIL_ABI_HPP
