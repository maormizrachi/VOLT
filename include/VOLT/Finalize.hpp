/*! \file Finalize.hpp
  \brief VOLT starts Kokkos when it first needs it and finalizes it at program exit, so programs call neither VOLT nor
  Kokkos to start or stop it. VOLT uses a Kokkos someone else started and never finalizes it. Without Kokkos, there is
  nothing to start.
*/
#ifndef VOLT_FINALIZE_HPP
#define VOLT_FINALIZE_HPP

namespace VOLT
{
/*! \brief Finalizes Kokkos now if VOLT started it. Only for a device runtime that must stop before MPI_Finalize
  (HIP with OFI); Kokkos cannot start again afterwards. */
void Finalize();
} // namespace VOLT

#endif // VOLT_FINALIZE_HPP
