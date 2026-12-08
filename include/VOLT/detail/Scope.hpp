/*! \file Scope.hpp
  \brief The two moments a VOLT::vector is copied for a loop. While a loop lambda is built (a capture scope), a
  copy borrows the data instead of copying it. While a loop prepares its lambda (a resolve scope), a copy also
  brings the data to where the loop runs and points at it there. Both scopes are per thread.
*/
#ifndef VOLT_DETAIL_SCOPE_HPP
#define VOLT_DETAIL_SCOPE_HPP

#include "VOLT/detail/Abi.hpp"

#include "VOLT/detail/Storage.hpp"

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
namespace detail
{
inline int &CaptureDepth()
{
    static thread_local int depth = 0;
    return depth;
}

//! \brief The space a loop being prepared on this thread runs in, or nullptr outside a resolve scope
inline const Space *&ResolvingSpace()
{
    static thread_local const Space *space = nullptr;
    return space;
}

//! \brief Open while a loop lambda is built (see VOLT_LAMBDA); closed by its ->* once the lambda exists
class CaptureScope
{
public:
    CaptureScope()
    {
        ++CaptureDepth();
    }

    CaptureScope(const CaptureScope &) = delete;
    CaptureScope &operator=(const CaptureScope &) = delete;

    ~CaptureScope()
    {
        this->End();
    }

    void End()
    {
        if(this->open_)
        {
            --CaptureDepth();
            this->open_ = false;
        }
    }

private:
    bool open_ = true;
};

//! \brief Open while a loop copies its lambda to run it: the copied vectors point at their data in `space`
class ResolveScope
{
public:
    ResolveScope(Space space, const char *file, int line) : space_(space), previousSpace_(ResolvingSpace()),
        previousSite_(CurrentSite())
    {
        ResolvingSpace() = &this->space_;
        CurrentSite() = LoopSite{file, line};
    }

    ResolveScope(const ResolveScope &) = delete;
    ResolveScope &operator=(const ResolveScope &) = delete;

    ~ResolveScope()
    {
        ResolvingSpace() = this->previousSpace_;
        CurrentSite() = this->previousSite_;
    }

private:
    Space space_;
    const Space *previousSpace_;
    LoopSite previousSite_;
};
} // namespace detail
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_DETAIL_SCOPE_HPP
