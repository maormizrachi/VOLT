/*! \file Span.hpp
  \brief A pointer and a size: what a stage loop sees of a VOLT::vector (Stage::Read gives Span<const T>,
  Stage::Write gives Span<T>). It owns nothing, and copying it copies the pointer, so a loop lambda captures it by
  value. Its constness is shallow, like a pointer's: a const Span<T> still gives writable elements. Host code uses
  the vector itself, not a span.
*/
#ifndef VOLT_SPAN_HPP
#define VOLT_SPAN_HPP

#include <cstddef>
#include <type_traits>
#include "VOLT/Macros.hpp"

namespace VOLT
{
template<typename T>
class Span
{
public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using size_type = std::size_t;

    Span() = default;
    VOLT_INLINE_FUNCTION Span(T *data, std::size_t size) : data_(data), size_(size) {}

    //! \brief Span<const T> from Span<T>
    template<typename U, typename = std::enable_if_t<std::is_same_v<const U, T> and not std::is_same_v<U, T>>>
    VOLT_INLINE_FUNCTION Span(const Span<U> &other) : data_(other.data()), size_(other.size())
    {
    }

    VOLT_INLINE_FUNCTION T &operator[](std::size_t i) const { return this->data_[i]; }
    VOLT_INLINE_FUNCTION T *data() const { return this->data_; }
    VOLT_INLINE_FUNCTION std::size_t size() const { return this->size_; }
    VOLT_INLINE_FUNCTION bool empty() const { return this->size_ == 0; }
    VOLT_INLINE_FUNCTION T *begin() const { return this->data_; }
    VOLT_INLINE_FUNCTION T *end() const { return this->data_ + this->size_; }
    VOLT_INLINE_FUNCTION T &front() const { return this->data_[0]; }
    VOLT_INLINE_FUNCTION T &back() const { return this->data_[this->size_ - 1]; }
    //! \brief Elements [offset, offset + count)
    VOLT_INLINE_FUNCTION Span subspan(std::size_t offset, std::size_t count) const
    {
        return Span(this->data_ + offset, count);
    }

private:
    T *data_ = nullptr;
    std::size_t size_ = 0;
};

static_assert(std::is_trivially_copyable_v<Span<double>>, "VOLT::Span must be trivially copyable");
static_assert(std::is_trivially_copyable_v<Span<const double>>, "VOLT::Span must be trivially copyable");
} // namespace VOLT

#endif // VOLT_SPAN_HPP
