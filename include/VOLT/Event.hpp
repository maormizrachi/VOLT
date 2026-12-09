/*! \file Event.hpp
  \brief The completion of work queued on the device: a loop (Stage::ForAsync) or a range copy
  (vector::CopyToHostAsync, CopyToDeviceAsync), to overlap it with the host's work (MPI progress, say):

    VOLT::Event done = stage.ForAsync(n, VOLT_LAMBDA(std::size_t i) { ... });
    while(not done.Ready())
        ProgressMessages();
    done.Wait();

  On the host's backends the work is done before the call returns, and its event is complete.
*/
#ifndef VOLT_EVENT_HPP
#define VOLT_EVENT_HPP

#include <memory>
#include "VOLT/detail/Runtime.hpp"

namespace VOLT
{
class Event
{
public:
    //! \brief A complete event
    Event() = default;

    //! \brief Whether the work has finished (it never blocks)
    bool Ready() const { return not this->state_ or detail::EventReady(this->state_->handle); }

    //! \brief Waits for the work
    void Wait() const
    {
        if(this->state_)
            detail::WaitEvent(this->state_->handle);
    }

    //! \brief The event at the current end of a stream's queue
    static Event Record(detail::Stream stream)
    {
        Event event;
        if(void *handle = detail::RecordEvent(stream))
            event.state_ = std::make_shared<State>(handle);
        return event;
    }

    //! \brief The runtime's handle (nullptr for a complete event)
    void *Handle() const { return this->state_ ? this->state_->handle : nullptr; }

private:
    struct State
    {
        explicit State(void *h) : handle(h) {}
        State(const State &) = delete;
        State &operator=(const State &) = delete;
        ~State() { detail::DestroyEvent(this->handle); }
        void *handle;
    };

    std::shared_ptr<State> state_;
};
} // namespace VOLT

#endif // VOLT_EVENT_HPP
