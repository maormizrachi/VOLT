/*! \file VOLT.hpp
  \brief VOLT - Versatile Offloading of Loops and Threads. One source for loops that run serially, on the host's
  threads or on a GPU, chosen per feature at run time; arrays that follow the loops to where they run.

  Everything is in namespace VOLT; the macros are VOLT_FUNCTION, VOLT_INLINE_FUNCTION, VOLT_LAMBDA,
  VOLT_CLASS_LAMBDA, VOLT_FOR, VOLT_CLASS_FOR and VOLT_REQUIRE. See README.md.
*/
#ifndef VOLT_VOLT_HPP
#define VOLT_VOLT_HPP

#include "VOLT/Atomic.hpp"
#include "VOLT/Config.hpp"
#include "VOLT/Event.hpp"
#include "VOLT/Initialize.hpp"
#include "VOLT/Loop.hpp"
#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"
#include "VOLT/Reduce.hpp"
#include "VOLT/Region.hpp"
#include "VOLT/Vector.hpp"

#endif // VOLT_VOLT_HPP
