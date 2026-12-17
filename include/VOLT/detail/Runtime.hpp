/*! \file Runtime.hpp
  \brief VOLT's compiled part (src/Runtime.cpp): the only code that sees Kokkos outside the loop headers. It owns
  Kokkos' lifetime, device and pinned memory, copies and events. Loops and copies are all queued on Kokkos' default
  instance (one stream), in order. Without Kokkos, it allocates host memory and every device call is a no-op.
*/
#ifndef VOLT_DETAIL_RUNTIME_HPP
#define VOLT_DETAIL_RUNTIME_HPP

#include <cstddef>

namespace VOLT::detail
{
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

//! \brief Device memory (only when the device has its own memory). FreeDevice waits for the device first, so a
//! loop in flight never sees its memory go; it does nothing after Kokkos was finalized.
void *AllocateDevice(std::size_t bytes);
void FreeDevice(void *pointer);

//! \brief Copies queued after the loops (they return before they finish; FenceDevice waits)
void CopyToDevice(void *device, const void *host, std::size_t bytes);
void CopyToHost(void *host, const void *device, std::size_t bytes);
void CopyOnDevice(void *to, const void *from, std::size_t bytes);
//! \brief Waits for the loops and copies queued so far
void FenceDevice(const char *label);

//! \brief The copies between the host and the device so far (VOLT_TRACE=1 also prints each one)
struct CopyCounts
{
    std::size_t uploads = 0, downloads = 0, uploadBytes = 0, downloadBytes = 0;
};
CopyCounts Copies();

//! \brief Events: a point in the device's queue (nullptr without a device; such an event is complete)
void *RecordEvent();
void WaitEvent(void *event);
void DestroyEvent(void *event);

void PushRegion(const char *name);
void PopRegion();
bool RegionsActive();
} // namespace VOLT::detail

#endif // VOLT_DETAIL_RUNTIME_HPP
