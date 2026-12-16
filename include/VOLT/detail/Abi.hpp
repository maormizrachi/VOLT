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

/* A CUDA, HIP or SYCL file is compiled twice, for the host and for the device, and the names below must be the same
   in both, or the host launches kernels the device code does not have. The device pass may not define _OPENMP even
   with the OpenMP flags (clang's and hipcc's never do), so there OpenMP is VOLT_OPENMP, which the host pass checks
   against _OPENMP both ways. */
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
#if defined(_OPENMP) || (defined(VOLT_OPENMP) && VOLT_OPENMP)
#define VOLT_DETAIL_HOST_OPENMP 1
#endif
#else
#if defined(VOLT_OPENMP) && VOLT_OPENMP && !defined(_OPENMP)
#error "VOLT was configured with its OpenMP backend, but this file is compiled without OpenMP: link VOLT::volt_host or VOLT::volt to its target"
#endif
#if defined(_OPENMP) && !(defined(VOLT_OPENMP) && VOLT_OPENMP) && (defined(__CUDACC__) || defined(__HIP__) || defined(SYCL_LANGUAGE_VERSION))
#error "This file has a device pass and the OpenMP flags, but VOLT was configured without its OpenMP backend: configure VOLT with VOLT_WITH_OPENMP=ON or drop the flags"
#endif
#ifdef _OPENMP
#define VOLT_DETAIL_HOST_OPENMP 1
#endif
#endif

#if defined(VOLT_DETAIL_HOST_OPENMP) && defined(VOLT_WITH_KOKKOS)
#define VOLT_ABI_NAMESPACE openmp_kokkos
#elif defined(VOLT_DETAIL_HOST_OPENMP)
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
