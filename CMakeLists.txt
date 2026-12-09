# VOLT - Versatile Offloading of Loops and Threads.
#  - VOLT::volt_host: vectors, spans, events, the configuration, host loops and math (VOLT/Host.hpp). Files that
#    link it are compiled by the host compiler: no Kokkos, ever.
#  - VOLT::volt: also the loops (VOLT/VOLT.hpp, VOLT::Stage) and, when enabled, Kokkos (the device backend); with a
#    CUDA or HIP Kokkos, Kokkos' launch compiler sends only these files to nvcc_wrapper or hipcc.
# Both carry OpenMP (VOLT's host-thread backend) and the small compiled runtime (src/Runtime.cpp).
cmake_minimum_required(VERSION 3.16)
project(VOLT VERSION 0.2.0 LANGUAGES CXX)

if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

option(VOLT_WITH_OPENMP "VOLT's host-thread backend (OpenMP)" ON)
set(VOLT_WITH_KOKKOS "AUTO" CACHE STRING "The device backend through Kokkos: ON, OFF or AUTO (when Kokkos is found)")
set_property(CACHE VOLT_WITH_KOKKOS PROPERTY STRINGS ON OFF AUTO)
option(VOLT_STRICT_FP "No floating-point contraction on the device (--fmad=false; -ffp-contract=off on HIP)" OFF)
option(VOLT_BUILD_EXAMPLES "Build VOLT's examples" OFF)
option(VOLT_BUILD_REGRESSION_TESTS "Build VOLT's THUNDER regression tests" OFF)

# Kokkos: an enclosing project may have found it already (it then owns Kokkos' compiler settings). The launch
# compiler sends exactly the files of targets that link Kokkos::kokkos to Kokkos' compiler.
set(_volt_kokkos OFF)
if(NOT VOLT_WITH_KOKKOS STREQUAL "OFF")
  if(NOT TARGET Kokkos::kokkos)
    if(VOLT_WITH_KOKKOS STREQUAL "ON")
      find_package(Kokkos CONFIG REQUIRED COMPONENTS launch_compiler)
    else()
      find_package(Kokkos CONFIG QUIET COMPONENTS launch_compiler)
    endif()
  endif()
  if(TARGET Kokkos::kokkos)
    set(_volt_kokkos ON)
  endif()
endif()
set(_volt_separate_device 0)
if(_volt_kokkos AND (Kokkos_DEVICES MATCHES "CUDA|HIP|SYCL"))
  set(_volt_separate_device 1)
endif()
if(VOLT_WITH_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

# The runtime: the configuration, Kokkos' lifetime, device memory, copies and events
add_library(volt_runtime STATIC src/Runtime.cpp)
set_target_properties(volt_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(volt_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(volt_runtime PUBLIC cxx_std_17)
# One value for the whole build: host-only files and device files agree on what a VOLT::vector holds
target_compile_definitions(volt_runtime PUBLIC VOLT_SEPARATE_DEVICE=${_volt_separate_device})
if(VOLT_WITH_OPENMP)
  target_link_libraries(volt_runtime PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(volt_runtime PUBLIC VOLT_OPENMP=1)
endif()
if(_volt_kokkos)
  target_link_libraries(volt_runtime PRIVATE Kokkos::kokkos)
  target_compile_definitions(volt_runtime PRIVATE VOLT_WITH_KOKKOS)
endif()

add_library(volt_host INTERFACE)
add_library(VOLT::volt_host ALIAS volt_host)
target_link_libraries(volt_host INTERFACE volt_runtime)

add_library(volt INTERFACE)
add_library(VOLT::volt ALIAS volt)
target_link_libraries(volt INTERFACE volt_host)
if(_volt_kokkos)
  target_link_libraries(volt INTERFACE Kokkos::kokkos)
  target_compile_definitions(volt INTERFACE VOLT_WITH_KOKKOS)
  if(VOLT_STRICT_FP)
    if(Kokkos_DEVICES MATCHES "CUDA")
      target_compile_options(volt INTERFACE $<$<COMPILE_LANGUAGE:CXX>:--fmad=false>)
    elseif(Kokkos_DEVICES MATCHES "HIP")
      target_compile_options(volt INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
    endif()
  endif()
endif()

# Whether VOLT has the device backend, for an enclosing project
set(VOLT_HAS_KOKKOS ${_volt_kokkos} CACHE INTERNAL "VOLT was configured with Kokkos")
message(STATUS "VOLT: OpenMP backend ${VOLT_WITH_OPENMP}, Kokkos device backend ${_volt_kokkos} "
               "(separate device memory: ${_volt_separate_device})")

include(GNUInstallDirs)
install(DIRECTORY include/VOLT DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS volt_runtime volt_host volt EXPORT VOLTTargets)
install(EXPORT VOLTTargets NAMESPACE VOLT:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VOLT)

if(VOLT_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(VOLT_BUILD_REGRESSION_TESTS)
  add_subdirectory(regression_tests)
endif()
