/*! \file Macros.hpp
  \brief The annotations a program writes for VOLT: functions that run on the host and the device, and the
  loop lambdas. They are the only macros VOLT asks for; everything else is in namespace VOLT.
*/
#ifndef VOLT_MACROS_HPP
#define VOLT_MACROS_HPP

#if defined(__CUDACC__) || defined(__HIPCC__)
#define VOLT_FUNCTION __host__ __device__
#define VOLT_INLINE_FUNCTION __host__ __device__ inline
#define VOLT_DETAIL_LAMBDA_ATTRIBUTES __host__ __device__
#else
#define VOLT_FUNCTION
#define VOLT_INLINE_FUNCTION inline
#define VOLT_DETAIL_LAMBDA_ATTRIBUTES
#endif

// Defined while compiling the device side of a CUDA or HIP translation unit
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define VOLT_DEVICE_CODE 1
#endif

/*! Before a host-device function template that some callers instantiate with host-only types (a std::vector
  sink): tells nvcc not to warn about those host instantiations. */
#if defined(__CUDACC__)
#define VOLT_HOST_DEVICE_TEMPLATE _Pragma("nv_exec_check_disable")
#else
#define VOLT_HOST_DEVICE_TEMPLATE
#endif

// The head of a loop lambda: its capture, attributes and the hidden context parameter (see VOLT_LAMBDA)
// mutable: the captured vectors are handles whose elements the loop writes (like a Kokkos::View's)
#define VOLT_DETAIL_LAMBDA_HEAD(...) \
    [=] VOLT_DETAIL_LAMBDA_ATTRIBUTES ([[maybe_unused]] const ::VOLT::LoopContext &volt_context_, __VA_ARGS__) mutable
#define VOLT_DETAIL_CLASS_LAMBDA_HEAD(...) \
    [=, *this] VOLT_DETAIL_LAMBDA_ATTRIBUTES \
    ([[maybe_unused]] const ::VOLT::LoopContext &volt_context_, __VA_ARGS__) mutable

/*! \brief The lambda of a loop that may run on the device: VOLT::For(n, VOLT_LAMBDA(std::size_t i) { ... }).
  It captures by value, and every VOLT::vector it captures becomes a handle the loop can move to where it runs
  (a capture scope is open while the lambda is built; C++17 evaluates the left operand of ->* first). In a member
  function, use VOLT_CLASS_LAMBDA, which copies the object instead of capturing `this`. The lambda takes a hidden
  first parameter, the loop's context, which VOLT_REQUIRE reports failures to.
*/
#define VOLT_LAMBDA(...) ::VOLT::detail::CaptureScope() ->* VOLT_DETAIL_LAMBDA_HEAD(__VA_ARGS__)

//! \brief VOLT_LAMBDA in a member function: copies *this into the lambda (a pointer to it is invalid on a device)
#define VOLT_CLASS_LAMBDA(...) ::VOLT::detail::CaptureScope() ->* VOLT_DETAIL_CLASS_LAMBDA_HEAD(__VA_ARGS__)

/*! \brief The loop statement: VOLT_FOR(n, i) { ... }; or VOLT_FOR("feature", n, i) { ... };
  It runs VOLT::For with a VOLT_LAMBDA taking the index `i` (a std::size_t); the statement object opens the
  capture scope. The trailing semicolon is required.
*/
#define VOLT_DETAIL_FOR_2(n, i) \
    ::VOLT::detail::ForStatement(::std::string_view(), (n), __FILE__, __LINE__) ->* \
    VOLT_DETAIL_LAMBDA_HEAD(::std::size_t i)
#define VOLT_DETAIL_FOR_3(feature, n, i) \
    ::VOLT::detail::ForStatement((feature), (n), __FILE__, __LINE__) ->* VOLT_DETAIL_LAMBDA_HEAD(::std::size_t i)
#define VOLT_DETAIL_CLASS_FOR_2(n, i) \
    ::VOLT::detail::ForStatement(::std::string_view(), (n), __FILE__, __LINE__) ->* \
    VOLT_DETAIL_CLASS_LAMBDA_HEAD(::std::size_t i)
#define VOLT_DETAIL_CLASS_FOR_3(feature, n, i) \
    ::VOLT::detail::ForStatement((feature), (n), __FILE__, __LINE__) ->* \
    VOLT_DETAIL_CLASS_LAMBDA_HEAD(::std::size_t i)
#define VOLT_DETAIL_SELECT(_1, _2, _3, NAME, ...) NAME
#define VOLT_FOR(...) VOLT_DETAIL_SELECT(__VA_ARGS__, VOLT_DETAIL_FOR_3, VOLT_DETAIL_FOR_2, unused)(__VA_ARGS__)
//! \brief VOLT_FOR in a member function (see VOLT_CLASS_LAMBDA)
#define VOLT_CLASS_FOR(...) \
    VOLT_DETAIL_SELECT(__VA_ARGS__, VOLT_DETAIL_CLASS_FOR_3, VOLT_DETAIL_CLASS_FOR_2, unused)(__VA_ARGS__)

/*! \brief In a VOLT_LAMBDA: if `condition` is false, records the failure `code` (an integer below 65536) for this
  item and leaves it. After the loop, VOLT::For throws VOLT::LoopError for the lowest failing item; a serial loop
  stops at the first failure, as a plain loop that throws would.
*/
#define VOLT_REQUIRE(condition, code) \
    do \
    { \
        if(!(condition)) \
        { \
            volt_context_.Fail(static_cast<unsigned>(code)); \
            return; \
        } \
    } while(false)

#endif // VOLT_MACROS_HPP
