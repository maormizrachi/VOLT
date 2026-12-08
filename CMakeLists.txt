# VOLT - Versatile Offloading of Loops and Threads. A header-only library: the target VOLT::volt carries the
# include directory, OpenMP (VOLT's host-thread backend) and, when enabled, Kokkos (the device backend).
cmake_minimum_required(VERSION 3.16)
project(VOLT VERSION 0.1.0 LANGUAGES CXX)

if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

option(VOLT_WITH_OPENMP "VOLT's host-thread backend (OpenMP)" ON)
set(VOLT_WITH_KOKKOS "AUTO" CACHE STRING "The device backend through Kokkos: ON, OFF or AUTO (when Kokkos is found)")
set_property(CACHE VOLT_WITH_KOKKOS PROPERTY STRINGS ON OFF AUTO)
option(VOLT_BUILD_EXAMPLES "Build VOLT's examples" OFF)
option(VOLT_BUILD_REGRESSION_TESTS "Build VOLT's THUNDER regression tests" OFF)

add_library(volt INTERFACE)
add_library(VOLT::volt ALIAS volt)
target_include_directories(volt INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(volt INTERFACE cxx_std_17)

# Files that include VOLT must all be compiled alike (VOLT/detail/Abi.hpp checks the OpenMP flags), so every target
# that includes VOLT, also through another library's headers, links VOLT::volt
if(VOLT_WITH_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(volt INTERFACE OpenMP::OpenMP_CXX)
  target_compile_definitions(volt INTERFACE VOLT_OPENMP=1)
endif()

# Kokkos: an enclosing project may have found it already (it then owns Kokkos' compiler settings)
set(_volt_kokkos OFF)
if(NOT VOLT_WITH_KOKKOS STREQUAL "OFF")
  if(NOT TARGET Kokkos::kokkos)
    if(VOLT_WITH_KOKKOS STREQUAL "ON")
      find_package(Kokkos CONFIG REQUIRED)
    else()
      find_package(Kokkos CONFIG QUIET)
    endif()
  endif()
  if(TARGET Kokkos::kokkos)
    set(_volt_kokkos ON)
    target_link_libraries(volt INTERFACE Kokkos::kokkos)
    target_compile_definitions(volt INTERFACE VOLT_WITH_KOKKOS)
  endif()
endif()
# Whether VOLT has the device backend, for an enclosing project
set(VOLT_HAS_KOKKOS ${_volt_kokkos} CACHE INTERNAL "VOLT was configured with Kokkos")
message(STATUS "VOLT: OpenMP backend ${VOLT_WITH_OPENMP}, Kokkos device backend ${_volt_kokkos}")

include(GNUInstallDirs)
install(DIRECTORY include/VOLT DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS volt EXPORT VOLTTargets)
install(EXPORT VOLTTargets NAMESPACE VOLT:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VOLT)

if(VOLT_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(VOLT_BUILD_REGRESSION_TESTS)
  add_subdirectory(regression_tests)
endif()
