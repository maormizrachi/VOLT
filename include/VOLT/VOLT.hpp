/*! \file VOLT.hpp
  \brief VOLT - Versatile Offloading of Loops and Threads. One source for loops that run serially, on the host's
  threads or on a GPU, chosen per feature at run time; vectors that follow the loops to where they run.

  This header is for files that run loops (VOLT::Stage); with Kokkos it includes Kokkos, so such files are compiled
  by Kokkos' compiler and link VOLT::volt. Files that only hold vectors and run host loops include VOLT/Host.hpp and
  link VOLT::volt_host: they never see Kokkos. The macros are VOLT_FUNCTION, VOLT_INLINE_FUNCTION and VOLT_LAMBDA.
  See README.md.
*/
#ifndef VOLT_VOLT_HPP
#define VOLT_VOLT_HPP

#include "VOLT/Host.hpp"
#include "VOLT/Atomic.hpp"
#include "VOLT/Stage.hpp"

#endif // VOLT_VOLT_HPP
