# VOLT — Versatile Offloading of Loops and Threads

VOLT is a small C++17 library for loops that run **serially, on the host's threads (OpenMP) or on a GPU (through
Kokkos)** from one source. Where each part of a program runs is chosen **per feature at run time**, and vectors
follow the loops to where they run, so a program has no executors, no device copies and no `#ifdef`s of its own.

Kokkos is optional: without it, VOLT has its Serial and OpenMP backends, and a feature configured for the GPU runs
on the host's threads.

## A first loop

```cpp
#include "VOLT/VOLT.hpp"

VOLT::vector<double> x(n, 1.0), y(n, 2.0);  // used like std::vector on the host
const double a = 3.0;

VOLT::Stage stage("solver.update");           // the feature's loops, in order
auto xs = stage.Read(x);                      // VOLT::Span<const double>, where the stage runs
auto ys = stage.Write(y);                     // VOLT::Span<double>
stage.For(n, VOLT_LAMBDA(std::size_t i) { ys[i] = a * xs[i] + ys[i]; });

double first = y[0];                          // on the host again (brought back if the loop ran on the GPU)
```

## What a programmer writes

Two rules are the whole model of a vector:

1. **Host code uses a `VOLT::vector` exactly like a `std::vector`**: `v[i]`, range-for, `data()`, `resize`,
   `push_back`. If a GPU loop wrote it, the first host access brings it back. Take a `const` reference where the
   host only reads, so the GPU's copy stays current.
2. **A stage loop checks each vector out**: `stage.Read(v)` to read it, `stage.Write(v)` to read and write it, and
   uses the returned `VOLT::Span` inside `stage.For`.

In detail:

- **`VOLT::vector<T>`**, for trivially copyable `T`. Where the GPU has its own memory, it keeps a copy there and
  knows which copy is current; elsewhere it is a plain array and the checks compile away. Each host access checks
  one byte (a load and a predicted branch), and host threads may index one vector together. `vector(n)`
  value-initializes like `std::vector`; `vector(n, VOLT::uninitialized)` does not (the first loop's threads then
  place the pages: NUMA first touch). `VOLT::Memory::Pinned` makes the host memory page-locked, for copies that
  overlap the loops.
- **`VOLT::Stage stage("feature")`**: one feature's loops. `stage.Read(v)` uploads `v` only if the GPU's copy is
  stale; `stage.Write(v)` also makes the host's copy stale.
- **Undefined elements are never uploaded**: after `clear()`, after `vector(n, VOLT::uninitialized)`, or after
  `resize(n, VOLT::uninitialized)` from size 0, until the host touches them or a loop writes them. A buffer that a
  loop fills anew each time is reused with `v.clear(); v.resize(n, VOLT::uninitialized);` before the stage.
- **Growing keeps the elements where they are**: `resize(n, VOLT::uninitialized)` on a vector a GPU loop wrote grows
  it on the GPU (a copy there), not through the host.
- **`stage.For(n, VOLT_LAMBDA(std::size_t i) { ... })`**: the loop. Its lambda captures spans and plain values; in a
  member function, members go to locals first (a GPU loop cannot use `this`; on nvcc the function is public). The
  body must compile for the GPU: `VOLT_FUNCTION` functions, no allocation, virtual calls, I/O or throw.
- **`stage.Sum<T>`, `Min<T>`, `Max<T>`, `MinLoc<T>`, `MaxLoc<T>`** (`VOLT_LAMBDA(std::size_t i) { return value; }`)
  and **`stage.ExclusiveScan(v)`**. On the host they are deterministic: fixed blocks joined in order, so results do
  not depend on the number of threads.
- **Failures**: `auto fail = stage.Failures();` then `fail(i, code)` in the loop; `stage.Check()` throws
  `VOLT::LoopError` for the lowest failing item. Loops that do not ask pay nothing.
- **Asynchrony**: on the GPU, a stage's loops are queued on one stream and the host goes on; host access to a
  vector waits for the loops that wrote it. `stage.ForAsync` returns a `VOLT::Event` (`Ready()`, `Wait()`).
  `v.CopyToHostAsync(first, count)` and `v.CopyToDeviceAsync(first, count)` move a range on a second stream, for
  message buffers in transport waves (see `examples/async_waves.cpp`).
- **`VOLT::HostParallelFor(feature, n, [&](std::size_t i) { ... })`**: a host-only loop (any C++: `std::vector`, virtual
  calls, exceptions), serial or on the host's threads. A loop started inside a parallel loop runs serially.
- `stage.Fill(v, value)` sets every element where the stage runs (nothing is uploaded).
- **`VOLT::Sched::Dynamic`** (the last argument of `For`, `ForAsync` and `HostParallelFor`; the default is
  `VOLT::Sched::Static`, as OpenMP's schedules): items of uneven cost; the host's threads take them in small chunks.
  `VOLT::ThreadIndex()` is the host thread running an item, for per-thread buffers. `stage.ExclusiveScan(v, count)`
  scans only the first `count` elements.
- `VOLT::Atomic*`, `VOLT::Min/Max/Abs/Sqrt/Exp/Log/Log1p/NextAfter/...`, `VOLT::IsFinite/IsNan` (right under fast
  math), `VOLT::Largest<T>()`, `VOLT::Region` (profiler regions).

## Features: where each part runs

A feature is a plain string; `""` (`default` in files) is the default feature. The choice comes from
`VOLT::SetExecution`/`VOLT::Configure` calls, or from the file named by `VOLT_CONFIG`:

```
# feature        backend  threads  gpus
default          openmp   8        0
solver.fluxes    openmp   8        0
solver.particles gpu      0        1
```

Names form a hierarchy at their dots: a feature that is not configured runs as its nearest configured parent, so
`solver.fluxes.hllc` runs as `solver.fluxes` until it has a line of its own, then as `solver`, then as `default`.
Without a configuration, loops run on OpenMP with `OMP_NUM_THREADS` threads (one thread when it is not set).

A stage's spans are valid only in that stage's loops: data that several stages share through raw pointers must be
checked out by stages of one feature.

## Examples

`examples/` has one program per concept: `saxpy`, `reduction`, `compaction`, `features`, `errors`,
`class_method` and `async_waves`. Build them with `-DVOLT_BUILD_EXAMPLES=ON`.

## Building and using VOLT

```cmake
add_subdirectory(VOLT)                         # or find_package(VOLT) after installing it
target_link_libraries(mykernels PRIVATE VOLT::volt)       # files that run stages (include VOLT/VOLT.hpp)
target_link_libraries(myhost PRIVATE VOLT::volt_host)     # files that only hold vectors / run HostParallelFor (VOLT/Host.hpp)
```

With a CUDA or HIP Kokkos, VOLT enables Kokkos' launch compiler: files of targets that link `VOLT::volt` go to
`nvcc_wrapper`/`hipcc`, and files of `VOLT::volt_host` targets stay on the host compiler, so VTK, CGAL or HDF5
never meet nvcc. Both kinds of files share `VOLT::vector`s freely. Every target that includes VOLT links one of the
two (a file compiled without the OpenMP flags of an OpenMP VOLT does not compile).

| CMake option | Default | |
| --- | --- | --- |
| `VOLT_WITH_OPENMP` | `ON` | VOLT's host-thread backend |
| `VOLT_WITH_KOKKOS` | `AUTO` | The GPU backend: `ON`, `OFF`, or `AUTO` (when `find_package(Kokkos)` finds it; set `Kokkos_ROOT`) |
| `VOLT_STRICT_FP` | `OFF` | No floating-point contraction on the GPU (`--fmad=false`), for results closer to the host's |
| `VOLT_BUILD_EXAMPLES` | `OFF` | Build `examples/` |
| `VOLT_BUILD_REGRESSION_TESTS` | `OFF` | Build the THUNDER regression cases |

VOLT starts Kokkos when it first needs it and finalizes it at exit: a program calls nothing to start or stop it
(`VOLT::Finalize()` finalizes it earlier, only for HIP with OFI, where it must stop before `MPI_Finalize`). `VOLT_TRACE=1` prints every copy
between the host and the GPU.

## Tests

The regression tests run with [THUNDER](https://github.com/maormizrachi/THUNDER) (a submodule):

```bash
git submodule update --init regression_tests/THUNDER
./regression_tests/run_all.sh --list-tests
./regression_tests/run_all.sh
./regression_tests/run_all.sh --with-kokkos --kokkos-root /path/to/kokkos
```

They check `VOLT::vector`'s semantics, that every backend gives the same results (bit for bit on the host, for any
number of threads), that copies happen only when needed (counted), host-only and loop files sharing vectors,
failures, configuration, asynchronous loops and range copies.
