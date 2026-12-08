/*! \file Region.hpp
  \brief A named region for profilers (Kokkos Tools' regions with Kokkos; nothing otherwise):

    {
        VOLT::Region region("solver/particles/advance");
        ...
    }
*/
#ifndef VOLT_REGION_HPP
#define VOLT_REGION_HPP

#include "VOLT/detail/Abi.hpp"

#ifdef VOLT_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
class Region
{
public:
    explicit Region(const char *name)
    {
#ifdef VOLT_WITH_KOKKOS
        this->active_ = Kokkos::is_initialized();
        if(this->active_)
            Kokkos::Profiling::pushRegion(name);
#else
        (void)name;
#endif
    }

    Region(const Region &) = delete;
    Region &operator=(const Region &) = delete;

    ~Region()
    {
#ifdef VOLT_WITH_KOKKOS
        if(this->active_)
            Kokkos::Profiling::popRegion();
#endif
    }

private:
#ifdef VOLT_WITH_KOKKOS
    bool active_ = false;
#endif
};
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_REGION_HPP
