/*! \file Initialize.hpp
  \brief Starts Kokkos when VOLT first needs it and finalizes it at program exit, so programs never call
  Kokkos::initialize or Kokkos::finalize. Without Kokkos, there is nothing to start.

  Whichever library starts Kokkos first owns it; VOLT finds a Kokkos someone else started and never finalizes it.
  The instance is a function-local static of an inline function, so it is one object for the whole program:
   - Kokkos registers its execution spaces from its own static initializers; a namespace-scope global could run
     Kokkos::initialize before those (the order of static initialization across files is unspecified).
   - Kokkos::initialize starts the device runtime (CUDA/HIP), which registers its own exit handlers while this
     constructor runs, so this destructor runs before them, while the device runtime is still usable.
*/
#ifndef VOLT_INITIALIZE_HPP
#define VOLT_INITIALIZE_HPP

#include "VOLT/detail/Abi.hpp"

#include "VOLT/Config.hpp"
#ifdef VOLT_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
namespace detail
{
class KokkosOwner
{
public:
    static KokkosOwner &Instance()
    {
        static KokkosOwner instance;
        return instance;
    }

    static bool &Created()
    {
        static bool created = false;
        return created;
    }

    void Finalize()
    {
#ifdef VOLT_WITH_KOKKOS
        if(this->startedHere_ and Kokkos::is_initialized() and not Kokkos::is_finalized())
            Kokkos::finalize();
#endif
        this->startedHere_ = false;
    }

    KokkosOwner(const KokkosOwner &) = delete;
    KokkosOwner &operator=(const KokkosOwner &) = delete;

    ~KokkosOwner()
    {
        this->Finalize();
    }

private:
    KokkosOwner()
    {
        Created() = true;
#ifdef VOLT_WITH_KOKKOS
        if(not Kokkos::is_initialized() and not Kokkos::is_finalized())
        {
            // The host pool is as large as the largest thread count a feature asks for; each rank uses the GPU
            // of its rank on the node
            Kokkos::InitializationSettings settings;
            const int threads = Configuration::Instance().MaxThreads();
            if(threads > 0)
                settings.set_num_threads(threads);
            settings.set_map_device_id_by("mpi_rank");
            Kokkos::initialize(settings);
            this->startedHere_ = true;
        }
#endif
    }

    bool startedHere_ = false;
};
} // namespace detail

//! \brief Starts Kokkos now if VOLT has it and nobody started it yet (VOLT also does this on first use)
inline void Initialize()
{
    detail::KokkosOwner::Instance();
}

/*! \brief Finalizes Kokkos now if VOLT started it, e.g. before MPI_Finalize when the device runtime shares
  resources with MPI (HIP with OFI). Kokkos cannot start again afterwards. */
inline void Finalize()
{
    if(detail::KokkosOwner::Created())
        detail::KokkosOwner::Instance().Finalize();
}
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_INITIALIZE_HPP
