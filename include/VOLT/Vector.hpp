/*! \file Vector.hpp
  \brief VOLT::vector: an array that follows the loops to where they run. Two rules are the whole model:
   - The host uses it exactly like a std::vector: v[i], range-for, data(), resize, push_back.
   - A stage loop gets it from its VOLT::Stage: stage.Read(v) to read it, stage.Write(v) to read and write it, and
     uses the VOLT::Span it returns inside stage.For.

  Where the device has its own memory (CUDA, HIP), the vector keeps a second copy there and remembers which copies
  are current, and moves the elements only when needed:
   - Read uploads the elements if the device's copy is stale; Write also marks the host's copy stale.
   - Host access brings the elements back first if a loop wrote them. Access through a const vector reads; any
     other access (non-const operator[], data(), begin(), resize, push_back) writes, and marks the device's copy
     stale: take a const reference for a loop that only reads. Each access checks one byte (the vector's state),
     so a host loop that indexes the vector costs a load and a predicted branch per access; host threads may index
     one vector together.
   - Nothing is uploaded while the elements are undefined: after clear(), after construction with
     VOLT::uninitialized, or after resize(n, VOLT::uninitialized) from size 0, until the host touches them or a
     loop writes them. A buffer a loop fills anew each time is reused with clear() and then
     resize(n, VOLT::uninitialized), and is never uploaded.
   - resize(n, VOLT::uninitialized) keeps the elements where they are current: a vector a loop wrote grows on the
     device (a copy there), not through the host.
  Elsewhere there is one copy, and all of this compiles away: the vector is a plain array.

  Unlike std::vector, the elements are trivially copyable (they are copied with memcpy, to the device and when the
  vector grows), and capacity grows by at least an eighth on resize. vector(n) and resize(n) value-initialize the
  new elements, as std::vector does; vector(n, VOLT::uninitialized) and resize(n, VOLT::uninitialized) leave them
  as they are (the threads of the first loop that writes them then place their pages: NUMA first touch).

  Range copies (CopyToHostAsync, CopyToDeviceAsync) move elements [first, first + count) on a second stream, so they
  overlap the loops; they are for message buffers, whose other elements do not matter: the copy makes its
  destination's copy current for the whole vector. Use Memory::Pinned for them, or they block.
*/
#ifndef VOLT_VECTOR_HPP
#define VOLT_VECTOR_HPP

#include "VOLT/detail/Abi.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "VOLT/Event.hpp"
#include "VOLT/Span.hpp"
#include "VOLT/detail/Runtime.hpp"

namespace VOLT
{
//! \brief Where a vector's host elements live
enum class Memory : unsigned char
{
    Default, //!< aligned host memory
    Pinned   //!< page-locked host memory, for range copies that overlap the loops
};

//! \brief Tag: new elements are left uninitialized
struct Uninitialized
{
};
inline constexpr Uninitialized uninitialized{};

namespace detail
{
//! \brief How a loop uses a vector (Replace, for Stage::Fill: the loop writes every element, nothing is uploaded)
enum class Use : unsigned char
{
    Read,
    Write,
    Replace
};

/*! \brief A vector's state: which of its copies are current, as bits of one byte that the vector holds. The host's
  accesses check it inline (one load); the rest of it changes only under DeviceCopy's lock. */
using State = std::atomic<unsigned char>;
enum StateBit : unsigned char
{
    HostStale = 1,     //!< a loop on the device wrote the elements since the host's copy was current
    HostBusy = 2,      //!< a queued copy still uses the host's elements (DeviceCopy::busyEvent)
    DeviceCurrent = 4, //!< the device's copy is current
    Undefined = 8      //!< the elements are undefined: nothing to upload
};
//! \brief The bits that send a host read, and a host write, to DeviceCopy::ForHost
inline constexpr unsigned char hostReadBits = HostStale | HostBusy | Undefined;
inline constexpr unsigned char hostWriteBits = hostReadBits | DeviceCurrent;

//! \brief The device's copy of a vector (only where the device has its own memory); its functions update `state`
struct DeviceCopy
{
    std::mutex lock;
    void *busyEvent = nullptr;
    void *device = nullptr;
    std::size_t deviceBytes = 0;

    DeviceCopy() = default;
    DeviceCopy(const DeviceCopy &) = delete;
    DeviceCopy &operator=(const DeviceCopy &) = delete;
    ~DeviceCopy();

    //! \brief Before the host uses its elements: brings them back if stale, waits for queued copies that use them
    void ForHost(State &state, void *host, std::size_t bytes, bool write);

    //! \brief The elements become undefined (nothing is brought back or uploaded until they are written)
    void SetUndefined(State &state);

    //! \brief Before the host replaces every element (nothing is brought back)
    void ForHostReplace(State &state);

    //! \brief Before the host frees or moves its elements
    void WaitHostIdle(State &state);

    //! \brief The device's elements for a loop (uploads them unless they are current, undefined, or overwritten)
    void *ForDevice(State &state, const void *host, std::size_t bytes, Use use, bool pinned);

    //! \brief Room for `bytes` on the device, keeping the first `keptBytes` (copied on the device; the state stays)
    void Grow(std::size_t keptBytes, std::size_t bytes);

    Event CopyRangeToHost(State &state, void *host, std::size_t offset, std::size_t bytes);
    Event CopyRangeToDevice(State &state, const void *host, std::size_t offset, std::size_t bytes,
                            std::size_t totalBytes);

private:
    void WaitBusyLocked(State &state);
    void EnsureDeviceLocked(State &state, std::size_t bytes);
};

struct VectorAccess;
} // namespace detail

template<typename T>
class vector
{
    static_assert(std::is_trivially_copyable_v<T>, "VOLT::vector: the elements must be trivially copyable");
    static_assert(not std::is_const_v<T> and not std::is_volatile_v<T>,
                  "VOLT::vector<const T>: a loop reads a vector through Stage::Read, which gives a Span<const T>");

public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = T &;
    using const_reference = const T &;
    using pointer = T *;
    using const_pointer = const T *;
    using iterator = T *;
    using const_iterator = const T *;

    vector() : device_(MakeDevice()) {}

    explicit vector(Memory memory) : memory_(memory), device_(MakeDevice()) {}

    //! \brief count value-initialized elements
    explicit vector(std::size_t count, Memory memory = Memory::Default) : vector(memory) { this->resize(count); }

    //! \brief count uninitialized elements
    vector(std::size_t count, Uninitialized, Memory memory = Memory::Default) : vector(memory)
    {
        this->resize(count, uninitialized);
    }

    vector(std::size_t count, const T &value, Memory memory = Memory::Default) : vector(memory)
    {
        this->resize(count, value);
    }

    vector(std::initializer_list<T> values) : vector() { this->assign(values.begin(), values.end()); }

    //! \brief A copy of a std::vector
    vector(const std::vector<T> &values) : vector() { this->assign(values.begin(), values.end()); }

    template<typename Iterator, typename = typename std::iterator_traits<Iterator>::iterator_category>
    vector(Iterator first, Iterator last) : vector()
    {
        this->assign(first, last);
    }

    vector(const vector &other) : memory_(other.memory_), device_(MakeDevice())
    {
        this->Reallocate(other.size());
        if(not other.empty())
            std::memcpy(static_cast<void *>(this->data_), other.data(), other.size() * sizeof(T));
        this->size_ = other.size();
    }

    vector(vector &&other) noexcept :
        data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
        capacity_(std::exchange(other.capacity_, 0)), memory_(other.memory_), device_(std::move(other.device_)),
        state_(other.state_.exchange(0, std::memory_order_relaxed))
    {
    }

    vector &operator=(const vector &other)
    {
        if(this != &other)
            this->assign(other.begin(), other.end());
        return *this;
    }

    vector &operator=(vector &&other) noexcept
    {
        if(this != &other)
        {
            vector moved(std::move(other));
            this->swap(moved);
        }
        return *this;
    }

    vector &operator=(std::initializer_list<T> values)
    {
        this->assign(values.begin(), values.end());
        return *this;
    }

    ~vector() { this->Free(); }

    // Elements (a non-const access writes: see the file's description)
    T &operator[](std::size_t i) { return this->data()[i]; }
    const T &operator[](std::size_t i) const { return this->data()[i]; }
    T &at(std::size_t i) { return this->data()[this->Checked(i)]; }
    const T &at(std::size_t i) const { return this->data()[this->Checked(i)]; }
    T *data()
    {
        this->ForHost(true);
        return this->data_;
    }
    const T *data() const
    {
        this->ForHost(false);
        return this->data_;
    }
    T *begin() { return this->data(); }
    T *end() { return this->data() + this->size_; }
    const T *begin() const { return this->data(); }
    const T *end() const { return this->data() + this->size_; }
    const T *cbegin() const { return this->data(); }
    const T *cend() const { return this->data() + this->size_; }
    T &front() { return this->data()[0]; }
    const T &front() const { return this->data()[0]; }
    T &back() { return this->data()[this->size_ - 1]; }
    const T &back() const { return this->data()[this->size_ - 1]; }

    std::size_t size() const { return this->size_; }
    bool empty() const { return this->size_ == 0; }
    std::size_t capacity() const { return this->capacity_; }
    Memory memory() const { return this->memory_; }

    void reserve(std::size_t count)
    {
        if(count > this->capacity_)
        {
            this->ForHostMove();
            this->Reallocate(count);
        }
    }

    //! \brief Resizes; new elements are value-initialized
    void resize(std::size_t count)
    {
        const std::size_t old = this->Grow(count, true);
        if(count > old)
            std::uninitialized_value_construct_n(this->data_ + old, count - old);
    }

    //! \brief Resizes; new elements are left uninitialized (from size 0, the elements are undefined)
    void resize(std::size_t count, Uninitialized) { this->Grow(count, false); }

    void resize(std::size_t count, const T &value)
    {
        const T copy = value; // value may be an element of this vector
        const std::size_t old = this->Grow(count, true);
        if(count > old)
            std::uninitialized_fill_n(this->data_ + old, count - old, copy);
    }

    //! \brief Removes every element (keeps the capacity); the elements are undefined until written
    void clear()
    {
        if constexpr(VOLT_SEPARATE_DEVICE)
            this->Device()->SetUndefined(this->state_);
        this->size_ = 0;
    }

    void shrink_to_fit()
    {
        if(this->capacity_ > this->size_)
        {
            this->ForHostMove();
            this->Reallocate(this->size_, true);
        }
    }

    void push_back(const T &value)
    {
        const T copy = value;
        const std::size_t old = this->Grow(this->size_ + 1, true);
        this->data_[old] = copy;
    }

    template<typename... Args>
    T &emplace_back(Args &&...args)
    {
        const T value = Make(std::forward<Args>(args)...);
        const std::size_t old = this->Grow(this->size_ + 1, true);
        this->data_[old] = value;
        return this->data_[old];
    }

    void pop_back()
    {
        this->ForHost(true);
        --this->size_;
    }

    void assign(std::size_t count, const T &value)
    {
        const T copy = value;
        this->clear();
        this->resize(count, copy);
    }

    template<typename Iterator, typename = typename std::iterator_traits<Iterator>::iterator_category>
    void assign(Iterator first, Iterator last)
    {
        if constexpr(std::is_base_of_v<std::forward_iterator_tag,
                                       typename std::iterator_traits<Iterator>::iterator_category>)
        {
            const std::size_t count = static_cast<std::size_t>(std::distance(first, last));
            std::vector<T> staged; // first..last may be this vector's own elements
            const T *source = nullptr;
            if constexpr(std::is_pointer_v<Iterator>)
            {
                source = first;
                if(count > 0 and source >= this->data_ and source < this->data_ + this->capacity_)
                {
                    staged.assign(first, last);
                    source = staged.data();
                }
            }
            else
            {
                staged.assign(first, last);
                source = staged.data();
            }
            this->clear();
            this->Grow(count, true);
            if(count > 0)
                std::memcpy(static_cast<void *>(this->data_), source, count * sizeof(T));
        }
        else
        {
            this->clear();
            for(; first != last; ++first)
                this->push_back(*first);
        }
    }

    //! \brief Appends [first, last) (insert at end())
    template<typename Iterator, typename = typename std::iterator_traits<Iterator>::iterator_category>
    void append(Iterator first, Iterator last)
    {
        const std::vector<T> staged(first, last);
        const std::size_t old = this->Grow(this->size_ + staged.size(), true);
        if(not staged.empty())
            std::memcpy(static_cast<void *>(this->data_ + old), staged.data(), staged.size() * sizeof(T));
    }

    void swap(vector &other) noexcept
    {
        std::swap(this->data_, other.data_);
        std::swap(this->size_, other.size_);
        std::swap(this->capacity_, other.capacity_);
        std::swap(this->memory_, other.memory_);
        std::swap(this->device_, other.device_);
        const unsigned char state = this->state_.load(std::memory_order_relaxed);
        this->state_.store(other.state_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        other.state_.store(state, std::memory_order_relaxed);
    }

    //! \brief A std::vector copy of the elements
    std::vector<T> to_std() const { return std::vector<T>(this->begin(), this->end()); }

    /*! \brief Copies elements [first, first + count) from the device to the host on the copy stream, after the
      loops queued so far; the host's copy becomes current (see the file's description). Host access waits for it. */
    Event CopyToHostAsync(std::size_t first, std::size_t count)
    {
        this->CheckRange(first, count);
        if constexpr(VOLT_SEPARATE_DEVICE)
            if(count > 0 and this->device_)
                return this->device_->CopyRangeToHost(this->state_, this->data_, first * sizeof(T),
                                                      count * sizeof(T));
        return Event();
    }

    /*! \brief Copies elements [first, first + count) from the host to the device on the copy stream; loops queued
      afterwards wait for it, and the device's copy becomes current (see the file's description). It does not wait
      for loops queued before: they must not use these elements (double-buffer the messages). */
    Event CopyToDeviceAsync(std::size_t first, std::size_t count)
    {
        this->CheckRange(first, count);
        if constexpr(VOLT_SEPARATE_DEVICE)
            if(count > 0 and this->device_)
                return this->device_->CopyRangeToDevice(this->state_, this->data_, first * sizeof(T),
                                                        count * sizeof(T), this->size_ * sizeof(T));
        return Event();
    }

private:
    friend struct detail::VectorAccess;

    static std::unique_ptr<detail::DeviceCopy> MakeDevice()
    {
        if constexpr(VOLT_SEPARATE_DEVICE)
            return std::make_unique<detail::DeviceCopy>();
        else
            return nullptr;
    }

    detail::DeviceCopy *Device()
    {
        if constexpr(VOLT_SEPARATE_DEVICE)
        {
            if(not this->device_) // a moved-from vector in use again
                this->device_ = MakeDevice();
        }
        return this->device_.get();
    }

    /*! \brief Before every host access: the fast path is one load of the state (acquire: on ARM, the elements a
      DeviceCopy brought back on another thread are then visible) and a branch that is predicted not taken */
    void ForHost(bool write) const
    {
        if constexpr(VOLT_SEPARATE_DEVICE)
        {
            const unsigned char bits = write ? detail::hostWriteBits : detail::hostReadBits;
            if(__builtin_expect((this->state_.load(std::memory_order_acquire) & bits) != 0, 0))
                const_cast<vector *>(this)->Device()->ForHost(this->state_, this->data_, this->size_ * sizeof(T),
                                                               write);
        }
        (void)write;
    }

    //! \brief Before the host moves its elements to a new buffer: they are there (undefined ones stay undefined)
    void ForHostMove()
    {
        if constexpr(VOLT_SEPARATE_DEVICE)
            if(not(this->state_.load(std::memory_order_relaxed) & detail::Undefined))
                this->ForHost(false);
    }

    std::size_t Checked(std::size_t i) const
    {
        if(i >= this->size_)
            throw std::out_of_range("VOLT::vector::at: index " + std::to_string(i) + " >= size " +
                                    std::to_string(this->size_));
        return i;
    }

    void CheckRange(std::size_t first, std::size_t count) const
    {
        if(first > this->size_ or count > this->size_ - first)
            throw std::out_of_range("VOLT::vector: range copy outside the vector");
    }

    /*! \brief Resizes to count, keeping the elements (new ones uninitialized); returns the old size. `written`: the
      caller writes the new elements on the host; otherwise, growing undefined (or no) elements keeps them undefined */
    std::size_t Grow(std::size_t count, bool written)
    {
        // Shrinking (or keeping the size) leaves the elements kept where they are current
        const std::size_t kept = this->size_;
        if(count <= kept)
        {
            this->size_ = count;
            return kept;
        }
        if constexpr(VOLT_SEPARATE_DEVICE)
        {
            const unsigned char state = this->state_.load(std::memory_order_relaxed);
            if(not written and (kept == 0 or (state & detail::Undefined)))
                this->Device()->SetUndefined(this->state_);
            else if(not written and (state & detail::DeviceCurrent))
                this->Device()->Grow(kept * sizeof(T), count * sizeof(T)); // the host's copy may stay stale
            else
                this->ForHost(true);
        }
        const std::size_t old = this->size_;
        if(count > this->capacity_)
            this->Reallocate(std::max(count + count / 8, this->capacity_ + this->capacity_ / 2));
        this->size_ = count;
        return old;
    }

    //! \brief Moves the elements to a new buffer of `capacity` elements (at least size_); stale ones are not copied
    void Reallocate(std::size_t capacity, bool exact = false)
    {
        if(capacity == this->capacity_ or (capacity < this->capacity_ and not exact))
            return;
        T *fresh = capacity > 0 ? static_cast<T *>(detail::AllocateHost(capacity * sizeof(T), this->Pinned()))
                                : nullptr;
        bool current = true;
        if constexpr(VOLT_SEPARATE_DEVICE)
            if(this->device_)
            {
                this->device_->WaitHostIdle(this->state_); // a copy in flight finishes first
                current = not(this->state_.load(std::memory_order_relaxed) & detail::HostStale);
            }
        if(this->size_ > 0 and current)
            std::memcpy(static_cast<void *>(fresh), this->data_, this->size_ * sizeof(T));
        this->Free();
        this->data_ = fresh;
        this->capacity_ = capacity;
    }

    void Free()
    {
        if(this->data_ == nullptr)
            return;
        if constexpr(VOLT_SEPARATE_DEVICE)
            if(this->device_)
                this->device_->WaitHostIdle(this->state_);
        detail::FreeHost(this->data_, this->Pinned());
        this->data_ = nullptr;
        this->capacity_ = 0;
    }

    bool Pinned() const { return this->memory_ == Memory::Pinned; }

    template<typename... Args>
    static T Make(Args &&...args)
    {
        if constexpr(std::is_constructible_v<T, Args...>)
            return T(std::forward<Args>(args)...);
        else
            return T{std::forward<Args>(args)...};
    }

    T *data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
    Memory memory_ = Memory::Default;
    std::unique_ptr<detail::DeviceCopy> device_; //!< only where the device has its own memory
    mutable detail::State state_{0};             //!< see detail::StateBit (only where the device has its own memory)
};

template<typename T>
bool operator==(const vector<T> &a, const vector<T> &b)
{
    return a.size() == b.size() and std::equal(a.begin(), a.end(), b.begin());
}

template<typename T>
bool operator!=(const vector<T> &a, const vector<T> &b)
{
    return not(a == b);
}

template<typename T>
void swap(vector<T> &a, vector<T> &b) noexcept
{
    a.swap(b);
}

namespace detail
{
//! \brief What a Stage takes from a vector: its elements where the loop runs
struct VectorAccess
{
    template<typename T>
    static Span<T> ForLoop(const vector<T> &values, bool onDevice, Use use)
    {
        vector<T> &v = const_cast<vector<T> &>(values); // Read never writes through the span
        if(v.size_ == 0)
            return Span<T>();
        if constexpr(VOLT_SEPARATE_DEVICE)
        {
            DeviceCopy *device = v.Device();
            if(onDevice)
                return Span<T>(static_cast<T *>(device->ForDevice(v.state_, v.data_, v.size_ * sizeof(T), use,
                                                                  v.Pinned())),
                               v.size_);
            if(use == Use::Replace)
                device->ForHostReplace(v.state_);
            else
                v.ForHost(use != Use::Read);
        }
        (void)onDevice;
        (void)use;
        return Span<T>(v.data_, v.size_);
    }
};
} // namespace detail
} // namespace VOLT

#endif // VOLT_VECTOR_HPP
