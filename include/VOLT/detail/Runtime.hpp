/*! \file Runtime.hpp
  \brief VOLT's compiled part (src/Runtime.cpp): the only code that sees Kokkos outside the loop headers. It owns
  Kokkos' lifetime, the two device streams (Compute for loops and the copies they need; Copy for the range copies
  that overlap them), device and pinned memory, copies and events. Without Kokkos, it allocates host memory and
  every device call is a no-op.
*/
#ifndef VOLT_DETAIL_RUNTIME_HPP
#define VOLT_DETAIL_RUNTIME_HPP

#include <cstddef>

namespace VOLT::detail
{
enum class Stream : unsigned char
{
    Compute, //!< loops, and the copies that bring a vector to where a loop runs
    Copy     //!< range copies that overlap the loops (vector::CopyToHostAsync, CopyToDeviceAsync)
};

//! \brief Whether VOLT's runtime was built with Kokkos
bool RuntimeHasKokkos();

//! \brief Whether the device has its own memory (the runtime's view; VOLT_SEPARATE_DEVICE must agree)
bool RuntimeSeparateDevice();

//! \brief Starts Kokkos if VOLT has it and nobody started it yet
void StartRuntime();

//! \brief Host memory: 64-byte aligned and left uninitialized; page-locked when `pinned` and the device has its
//! own memory
void *AllocateHost(std::size_t bytes, bool pinned);
void FreeHost(void *pointer, bool pinned);

//! \brief Device memory (only when the device has its own memory). FreeDevice waits for the device's streams
//! first, so a loop in flight never sees its memory go; it does nothing after Kokkos was finalized.
void *AllocateDevice(std::size_t bytes);
void FreeDevice(void *pointer);

//! \brief Copies queued on `stream` (they return before they finish; FenceStream waits)
void CopyToDevice(void *device, const void *host, std::size_t bytes, Stream stream);
void CopyToHost(void *host, const void *device, std::size_t bytes, Stream stream);
void CopyOnDevice(void *to, const void *from, std::size_t bytes, Stream stream);
void FenceStream(Stream stream, const char *label);

//! \brief The copies between the host and the device so far (VOLT_TRACE=1 also prints each one)
struct CopyCounts
{
    std::size_t uploads = 0, downloads = 0, uploadBytes = 0, downloadBytes = 0;
};
CopyCounts Copies();

//! \brief Events: a point in a stream's queue (nullptr without a device; such an event is complete)
void *RecordEvent(Stream stream);
//! \brief Makes `stream` wait (on the device, without blocking the host) for `event`
void StreamWaitEvent(Stream stream, void *event);
bool EventReady(void *event);
void WaitEvent(void *event);
void DestroyEvent(void *event);

//! \brief Kokkos::DefaultExecutionSpace of a stream, as void* (Stage.hpp casts it back)
void *ExecutionSpace(Stream stream);

void PushRegion(const char *name);
void PopRegion();
bool RegionsActive();
} // namespace VOLT::detail

#endif // VOLT_DETAIL_RUNTIME_HPP
