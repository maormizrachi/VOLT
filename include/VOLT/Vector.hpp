/*! \file Vector.hpp
  \brief VOLT::vector: a std::vector on the host that loops can use wherever they run.

  In host code it behaves like std::vector<T>: the same interface, and copying it copies the data. Captured by a
  VOLT_LAMBDA, it becomes a handle to the data instead (like a Kokkos::View): the loop brings the data to where it
  runs, and the next access elsewhere brings it back, only when that copy is stale.

  - host() is the std::vector itself (current), for code that takes a std::vector: getting it costs one check,
    so a hot host loop should take host() once instead of indexing the VOLT::vector.
  - vector<const T> is a read-only view of a vector<T> (it converts implicitly). Loops never copy back the data
    they only read through a view. view() gives a writable view.
  - A view and a loop handle borrow the data of the vector they came from, which must outlive them.
*/
#ifndef VOLT_VECTOR_HPP
#define VOLT_VECTOR_HPP

#include "VOLT/detail/Abi.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "VOLT/Macros.hpp"
#include "VOLT/detail/Scope.hpp"
#include "VOLT/detail/Storage.hpp"

namespace VOLT
{
inline namespace VOLT_ABI_NAMESPACE
{
//! \brief A pointer and a length, usable in loops on the host and the device
template<typename T>
class span
{
public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using size_type = std::size_t;

    VOLT_FUNCTION span() = default;
    VOLT_FUNCTION span(T *data, std::size_t size) : data_(data), size_(size) {}

    VOLT_FUNCTION T &operator[](std::size_t i) const { return this->data_[i]; }
    VOLT_FUNCTION T *data() const { return this->data_; }
    VOLT_FUNCTION std::size_t size() const { return this->size_; }
    VOLT_FUNCTION bool empty() const { return this->size_ == 0; }
    VOLT_FUNCTION T *begin() const { return this->data_; }
    VOLT_FUNCTION T *end() const { return this->data_ + this->size_; }
    VOLT_FUNCTION T &front() const { return this->data_[0]; }
    VOLT_FUNCTION T &back() const { return this->data_[this->size_ - 1]; }
    VOLT_FUNCTION span subspan(std::size_t offset, std::size_t count) const { return span(this->data_ + offset, count); }

private:
    T *data_ = nullptr;
    std::size_t size_ = 0;
};

namespace detail
{
struct Access;
}

template<typename T>
class vector
{
    static_assert(not std::is_same_v<std::remove_const_t<T>, bool>,
                  "VOLT::vector<bool> is not supported (std::vector<bool> has no contiguous storage); use std::uint8_t");

public:
    using value_type = std::remove_const_t<T>;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = T &;
    using const_reference = const T &;
    using pointer = T *;
    using const_pointer = const T *;
    using iterator = T *;
    using const_iterator = const T *;

    //! \brief Whether this is a read-only view (vector<const T>)
    static constexpr bool readOnly = std::is_const_v<T>;

private:
    using StorageType = detail::Storage<value_type>;

    enum class State : std::uint8_t
    {
        Owner,  // owns its data, like a std::vector
        View,   // borrows the data of another vector (a capture, or a vector<const T>)
        Handle  // a view pointing at the data where a loop runs
    };

    template<typename U>
    using IfWritable = std::enable_if_t<not std::is_const_v<U>, int>;

public:
    //! \brief An empty vector (an empty view for vector<const T>)
    vector() noexcept : state_(readOnly ? State::View : State::Owner) {}

    template<typename U = T, IfWritable<U> = 0>
    explicit vector(std::size_t count) : storage_(new StorageType(std::vector<value_type>(count))) {}

    template<typename U = T, IfWritable<U> = 0>
    vector(std::size_t count, const value_type &value) :
        storage_(new StorageType(std::vector<value_type>(count, value))) {}

    template<typename U = T, IfWritable<U> = 0>
    vector(std::initializer_list<value_type> values) : storage_(new StorageType(std::vector<value_type>(values))) {}

    //! \brief A copy of `values`
    template<typename U = T, IfWritable<U> = 0>
    vector(const std::vector<value_type> &values) : storage_(new StorageType(std::vector<value_type>(values))) {}

    //! \brief Takes the buffer of `values` (no copy)
    template<typename U = T, IfWritable<U> = 0>
    vector(std::vector<value_type> &&values) : storage_(new StorageType(std::move(values))) {}

    template<typename Iterator, typename U = T, IfWritable<U> = 0,
             typename = std::enable_if_t<not std::is_integral_v<Iterator>,
                                         typename std::iterator_traits<Iterator>::iterator_category>>
    vector(Iterator first, Iterator last) : storage_(new StorageType(std::vector<value_type>(first, last))) {}

    //! \brief A read-only view of `other` (vector<const T> from vector<T>)
    template<typename U, typename = std::enable_if_t<readOnly and std::is_same_v<U, value_type>>>
    VOLT_FUNCTION vector(const vector<U> &other) : storage_(other.storage_), data_(other.data_), size_(other.size_),
        state_(other.state_ == vector<U>::State::Handle ? State::Handle : State::View)
    {
    }

    VOLT_FUNCTION vector(const vector &other) : storage_(other.storage_), data_(other.data_), size_(other.size_),
        state_(other.state_)
    {
#ifndef VOLT_DEVICE_CODE
        this->CopyFrom(other);
#endif
    }

    VOLT_FUNCTION vector(vector &&other) noexcept : storage_(other.storage_), data_(other.data_), size_(other.size_),
        state_(other.state_)
    {
#ifndef VOLT_DEVICE_CODE
        if(this->state_ == State::Owner)
            other.storage_ = nullptr;
#endif
    }

    vector &operator=(const vector &other)
    {
        if(this == &other)
            return *this;
        if(this->state_ == State::Owner)
        {
            if(other.storage_ == nullptr)
                this->Clear();
            else
                this->Own().HostWrite() = other.storage_->HostRead();
        }
        else
        {
            this->storage_ = other.storage_;
            this->data_ = other.data_;
            this->size_ = other.size_;
            this->state_ = other.state_ == State::Owner ? State::View : other.state_;
        }
        return *this;
    }

    vector &operator=(vector &&other) noexcept
    {
        if(this == &other)
            return *this;
        if(this->state_ == State::Owner and other.state_ == State::Owner)
        {
            std::swap(this->storage_, other.storage_);
            return *this;
        }
        return *this = static_cast<const vector &>(other);
    }

    VOLT_FUNCTION ~vector()
    {
#ifndef VOLT_DEVICE_CODE
        if(this->state_ == State::Owner)
            delete this->storage_;
#endif
    }

    // --- Element access (host and device)

    VOLT_FUNCTION T &operator[](std::size_t i)
    {
#ifdef VOLT_DEVICE_CODE
        return this->data_[i];
#else
        if(this->state_ == State::Handle)
            return this->data_[i];
        return this->HostPointer(not readOnly)[i];
#endif
    }

    VOLT_FUNCTION const T &operator[](std::size_t i) const
    {
#ifdef VOLT_DEVICE_CODE
        return this->data_[i];
#else
        if(this->state_ == State::Handle)
            return this->data_[i];
        return this->HostPointer(false)[i];
#endif
    }

    VOLT_FUNCTION std::size_t size() const
    {
#ifdef VOLT_DEVICE_CODE
        return this->size_;
#else
        if(this->state_ == State::Handle)
            return this->size_;
        return this->storage_ != nullptr ? this->storage_->HostAsIs().size() : 0;
#endif
    }

    VOLT_FUNCTION bool empty() const { return this->size() == 0; }

    VOLT_FUNCTION T *data()
    {
#ifdef VOLT_DEVICE_CODE
        return this->data_;
#else
        return this->state_ == State::Handle ? this->data_ : this->HostPointer(not readOnly);
#endif
    }

    VOLT_FUNCTION const T *data() const
    {
#ifdef VOLT_DEVICE_CODE
        return this->data_;
#else
        return this->state_ == State::Handle ? this->data_ : this->HostPointer(false);
#endif
    }

    VOLT_FUNCTION T *begin() { return this->data(); }
    VOLT_FUNCTION T *end() { return this->data() + this->size(); }
    VOLT_FUNCTION const T *begin() const { return this->data(); }
    VOLT_FUNCTION const T *end() const { return this->data() + this->size(); }
    VOLT_FUNCTION T &front() { return (*this)[0]; }
    VOLT_FUNCTION const T &front() const { return (*this)[0]; }
    VOLT_FUNCTION T &back() { return (*this)[this->size() - 1]; }
    VOLT_FUNCTION const T &back() const { return (*this)[this->size() - 1]; }

    //! \brief Elements [offset, offset + count) as a span
    VOLT_FUNCTION span<T> subspan(std::size_t offset, std::size_t count) { return span<T>(this->data() + offset, count); }
    VOLT_FUNCTION span<const T> subspan(std::size_t offset, std::size_t count) const
    {
        return span<const T>(this->data() + offset, count);
    }

    /*! \brief A writable view of this vector: it borrows the data (as vector<const T> does) and copies of it are
      views too, so it can be stored in structs that are passed around and captured by loops. */
    template<typename U = T, IfWritable<U> = 0>
    vector view()
    {
        vector result;
        if(this->state_ == State::Owner)
            result.storage_ = &this->Own();
        else
            result.storage_ = this->storage_;
        result.data_ = this->data_;
        result.size_ = this->size_;
        result.state_ = this->state_ == State::Handle ? State::Handle : State::View;
        return result;
    }

    // --- Host interface of an owning vector (std::vector's)

    //! \brief The std::vector itself, current (one check; it fetches the data first if a loop wrote it elsewhere)
    template<typename U = T, IfWritable<U> = 0>
    std::vector<value_type> &host()
    {
        return this->Shared().HostWrite();
    }

    const std::vector<value_type> &host() const
    {
        static const std::vector<value_type> empty;
        return this->storage_ != nullptr ? this->storage_->HostRead() : empty;
    }

    //! \brief Gives the buffer back as a std::vector (no copy); this vector becomes empty
    template<typename U = T, IfWritable<U> = 0>
    std::vector<value_type> release() &&
    {
        std::vector<value_type> values = std::move(this->Own().HostWrite());
        this->Clear();
        return values;
    }

    template<typename U = T, IfWritable<U> = 0>
    void resize(std::size_t count)
    {
        this->Own().HostWrite().resize(count);
    }

    template<typename U = T, IfWritable<U> = 0>
    void resize(std::size_t count, const value_type &value)
    {
        this->Own().HostWrite().resize(count, value);
    }

    template<typename U = T, IfWritable<U> = 0>
    void reserve(std::size_t count)
    {
        this->Own().HostWrite().reserve(count);
    }

    template<typename U = T, IfWritable<U> = 0>
    void clear()
    {
        this->Own().HostWrite().clear();
    }

    template<typename U = T, IfWritable<U> = 0>
    void push_back(const value_type &value)
    {
        this->Own().HostWrite().push_back(value);
    }

    template<typename U = T, IfWritable<U> = 0>
    void push_back(value_type &&value)
    {
        this->Own().HostWrite().push_back(std::move(value));
    }

    template<typename... Args, typename U = T, IfWritable<U> = 0>
    value_type &emplace_back(Args &&...args)
    {
        return this->Own().HostWrite().emplace_back(std::forward<Args>(args)...);
    }

    template<typename U = T, IfWritable<U> = 0>
    void pop_back()
    {
        this->Own().HostWrite().pop_back();
    }

    template<typename U = T, IfWritable<U> = 0>
    void assign(std::size_t count, const value_type &value)
    {
        this->Own().HostWrite().assign(count, value);
    }

    template<typename Iterator, typename U = T, IfWritable<U> = 0>
    void assign(Iterator first, Iterator last)
    {
        this->Own().HostWrite().assign(first, last);
    }

    std::size_t capacity() const
    {
        return this->storage_ != nullptr ? this->storage_->HostAsIs().capacity() : 0;
    }

    template<typename U = T, IfWritable<U> = 0>
    void swap(vector &other)
    {
        this->RequireOwner();
        other.RequireOwner();
        std::swap(this->storage_, other.storage_);
    }

private:
    template<typename>
    friend class vector;
    friend struct detail::Access;

    // Host semantics of a copy: a handle stays a handle; in a resolve scope the copy points at the data where the
    // loop runs; in a capture scope it borrows the data; otherwise an owner's copy owns a copy of the data
    void CopyFrom(const vector &other)
    {
        if(this->state_ == State::Handle)
            return;
        if(const detail::Space *space = detail::ResolvingSpace())
        {
            this->Resolve(*space);
            return;
        }
        if(detail::CaptureDepth() > 0 or other.state_ != State::Owner)
        {
            this->state_ = State::View;
            return;
        }
        this->storage_ = other.storage_ != nullptr ? new StorageType(std::vector<value_type>(other.storage_->HostRead()))
                                                   : nullptr;
        this->data_ = nullptr;
        this->state_ = State::Owner;
    }

    void Resolve(detail::Space space)
    {
        this->data_ = this->storage_ != nullptr ? this->storage_->Access(space, not readOnly) : nullptr;
        this->size_ = this->storage_ != nullptr ? this->storage_->HostAsIs().size() : 0;
        this->state_ = State::Handle;
    }

    T *HostPointer(bool write) const
    {
        if(this->storage_ == nullptr)
            return nullptr;
        if(write)
            return const_cast<T *>(this->storage_->HostWrite().data());
        return const_cast<T *>(this->storage_->HostRead().data());
    }

    void RequireOwner() const
    {
        if(this->state_ != State::Owner)
            throw std::logic_error("VOLT::vector: a view or a loop handle cannot change its size or ownership");
    }

    // The data of an owner (created when empty) or of a view (views of an empty vector have none)
    StorageType &Shared()
    {
        if(this->state_ == State::Owner)
            return this->Own();
        if(this->storage_ == nullptr)
            throw std::logic_error("VOLT::vector: a view of an empty vector has no std::vector");
        return *this->storage_;
    }

    StorageType &Own()
    {
        this->RequireOwner();
        if(this->storage_ == nullptr)
            this->storage_ = new StorageType();
        return *this->storage_;
    }

    void Clear()
    {
        if(this->state_ == State::Owner)
            delete this->storage_;
        this->storage_ = nullptr;
        this->data_ = nullptr;
        this->size_ = 0;
    }

    StorageType *storage_ = nullptr;
    T *data_ = nullptr; // a handle's data where its loop runs
    std::size_t size_ = 0;
    State state_ = State::Owner;
};

namespace detail
{
//! \brief VOLT's own access to a vector's data, for its algorithms (Scan)
struct Access
{
    template<typename T>
    static T *Data(vector<T> &values, Space space)
    {
        if(values.storage_ == nullptr)
            return nullptr;
        return values.storage_->Access(space, not vector<T>::readOnly);
    }
};
} // namespace detail
} // inline namespace VOLT_ABI_NAMESPACE
} // namespace VOLT

#endif // VOLT_VECTOR_HPP
