/*! \file Host.hpp
  \brief The part of VOLT that host-only files use (VOLT::volt_host): vectors, spans, events, the configuration,
  host loops, math and the device-callable annotations. It never includes Kokkos, so these files compile with the
  host compiler even when the loops run on a GPU.
*/
#ifndef VOLT_HOST_HPP
#define VOLT_HOST_HPP

#include "VOLT/Config.hpp"
#include "VOLT/Cpu.hpp"
#include "VOLT/Event.hpp"
#include "VOLT/HostParallelFor.hpp"
#include "VOLT/Finalize.hpp"
#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"
#include "VOLT/Region.hpp"
#include "VOLT/Span.hpp"
#include "VOLT/Vector.hpp"

#endif // VOLT_HOST_HPP
