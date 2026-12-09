/*! \file Macros.hpp
  \brief The annotations a program writes for VOLT: functions that run on the host and the device, and the loop
  lambdas. They are the only macros VOLT has; everything else is in namespace VOLT.
*/
#ifndef VOLT_MACROS_HPP
#define VOLT_MACROS_HPP

#if defined(__CUDACC__) || defined(__HIPCC__)
#define VOLT_FUNCTION __host__ __device__
#define VOLT_INLINE_FUNCTION __host__ __device__ inline
#else
#define VOLT_FUNCTION
#define VOLT_INLINE_FUNCTION inline
#endif

/*! \brief The lambda of a loop that may run on the device: stage.For(n, VOLT_LAMBDA(std::size_t i) { ... }).
  It captures by value: the spans that stage.Read and stage.Write gave (VOLT::Span is a pointer and a size; never
  the vectors themselves) and plain values. In a member
  function, copy the members the loop uses to locals first; on nvcc, the function must be public, and the lambda
  must not use `this`.
*/
#if defined(__CUDACC__) || defined(__HIPCC__)
#define VOLT_LAMBDA(...) [=] __host__ __device__(__VA_ARGS__)
#else
#define VOLT_LAMBDA(...) [=](__VA_ARGS__)
#endif

/*! Before a host-device function template that some callers instantiate with host-only types (a host lambda):
  tells nvcc not to warn about those host instantiations. */
#if defined(__CUDACC__)
#define VOLT_HOST_DEVICE_TEMPLATE _Pragma("nv_exec_check_disable")
#else
#define VOLT_HOST_DEVICE_TEMPLATE
#endif

// Defined while compiling the device side of a CUDA or HIP translation unit
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define VOLT_DEVICE_CODE 1
#endif

#endif // VOLT_MACROS_HPP
