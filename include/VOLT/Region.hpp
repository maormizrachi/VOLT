/*! \file Region.hpp
  \brief A named region for profilers (Kokkos Tools' regions with Kokkos; nothing otherwise):

    {
        VOLT::Region region("solver/particles/advance");
        ...
    }
*/
#ifndef VOLT_REGION_HPP
#define VOLT_REGION_HPP

#include "VOLT/detail/Runtime.hpp"

namespace VOLT
{
class Region
{
public:
    explicit Region(const char *name) : active_(detail::RegionsActive())
    {
        if(this->active_)
            detail::PushRegion(name);
    }

    Region(const Region &) = delete;
    Region &operator=(const Region &) = delete;

    ~Region()
    {
        if(this->active_)
            detail::PopRegion();
    }

private:
    bool active_;
};
} // namespace VOLT

#endif // VOLT_REGION_HPP
