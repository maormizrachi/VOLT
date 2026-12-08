# VOLT — Versatile Offloading of Loops and Threads

VOLT is a small, header-only C++17 library for loops that run **serially, on the host's threads (OpenMP) or on a
GPU (through Kokkos)** from one source. Where each part of a program runs is chosen **per feature at run time**,
and arrays follow the loops to where they run, so a program has no executors, no device copies and no
`#ifdef`s of its own.

Kokkos is optional: without it, VOLT has its Serial and OpenMP backends, and a feature configured for the GPU runs
on the host's threads.

## A first loop

```cpp
#include "VOLT/VOLT.hpp"

VOLT::vector<double> x(n, 1.0), y(n, 2.0);   // a std::vector on the host
VOLT_FOR(n, i) { y[i] += 3.0 * x[i]; };       // runs where the default feature runs
const std::vector<double> &result = y.host(); // the std::vector itself, current
```

The same loop as a function call:

```cpp
VOLT::For("solver.fluxes", n, VOLT_LAMBDA(std::size_t i) { y[i] += 3.0 * x[i]; });
```

## What a programmer writes

| | |
| --- | --- |
| `VOLT::vector<T>` | A `std::vector<T>` in host code (same interface; copying copies). Captured by a loop, it becomes a handle to the data where the loop runs. `host()` is the `std::vector` itself; `VOLT::vector<T>(std::move(v))` and `std::move(x).release()` exchange buffers with a `std::vector` without copying. |
| `VOLT::vector<const T>` | A read-only view of a `vector<T>` (converts implicitly). Loops never copy back what they only read. |
| `VOLT_FOR(n, i) { ... };`, `VOLT_FOR("feature", n, i) { ... };` | A loop over `i` in `[0, n)`. |
| `VOLT::For([feature,] n, VOLT_LAMBDA(std::size_t i) { ... })` | The same loop as a call. `VOLT::For` accepts only `VOLT_LAMBDA`s (a plain lambda would copy the vectors it captures). |
| `VOLT_CLASS_FOR`, `VOLT_CLASS_LAMBDA` | The same in a member function: they copy `*this` into the loop (a pointer to it is invalid on a GPU). |
| `VOLT_FUNCTION`, `VOLT_INLINE_FUNCTION` | Functions called inside a loop. |
| `VOLT_REQUIRE(condition, code)` | Inside a loop: records a failure; after the loop, `VOLT::LoopError` is thrown for the lowest failing item (`code()`, `index()`). |
| `VOLT::HostFor([feature,] n, [&](std::size_t i) { ... })` | A host-only loop: a plain lambda with `std::vector`, references, virtual calls and exceptions. Runs serially or on the host's threads; never compiled for the GPU. An exception is rethrown after the loop (the lowest item's). |
| `VOLT::Reduce<Reducer>([feature,] n, VOLT_LAMBDA(std::size_t i, value_type &partial) { ... })` | Reductions with `VOLT::Sum`, `Minimum`, `Maximum`, `MinLoc`, `MaxLoc` (`partial.KeepMin(value, i)`). |
| `VOLT::ExclusiveScan([feature,] values)` | An exclusive prefix sum in place; returns the total (offsets, compaction). |
| `VOLT::ForAsync(...)` | Returns a `VOLT::Event` at once on a GPU (`Ready()`, `Wait()`), to overlap device work with MPI progress. |
| `VOLT::AtomicAdd`, `AtomicFetchAdd`, `AtomicFetchMin`, `AtomicFetchMax` | Atomic updates that work on every backend. |
| `VOLT::Min`, `Max`, `Abs`, `Sqrt`, `Exp`, ... | Math for the host and the device. |
| `VOLT::Region region("name");` | A named region for profilers. |
| `VOLT::Threads([feature])` | The host threads a feature's loops run on (to split work into one part per thread). |

Inside a loop that may run on a GPU (`VOLT::For`, `VOLT_FOR`): only `VOLT_FUNCTION` functions, no allocation,
`std::vector`, virtual calls, I/O or `throw`; vectors of trivially copyable types. A GPU build rejects violations
at compile time (compiling a GPU backend in CI needs only `nvcc` or `hipcc`, not a GPU).

## Features: where each part runs

A feature is a string, such as `"solver.fluxes"`; `""` (no feature) is the default feature. Each feature runs on
`serial`, `openmp` or `gpu`, chosen in this order by:

1. `VOLT::SetExecution("solver.fluxes", VOLT::Backend::OpenMP, 8)` or `VOLT::Configure("volt.conf")` in code;
2. the file named by the `VOLT_CONFIG` environment variable (every MPI rank reads it);
3. the built-in default: OpenMP when VOLT has it, serial otherwise, with `OMP_NUM_THREADS` threads (one thread when
   it is not set, so MPI ranks never oversubscribe a node by accident).

```
# feature        backend  threads  gpus
default          openmp   8        0
solver.fluxes    openmp   8        0
solver.particles gpu      0        1
```

`threads` is the number of host threads (0: OpenMP's default); `gpus` is the number of GPUs per rank. With Kokkos,
the host thread pool is as large as the largest `threads` in the file, fixed at start. A loop started inside a
parallel loop runs serially on its thread. Arrays shared between features move by themselves; `VOLT_TRACE=1`
prints every copy between host and GPU with the loop that caused it.

## Examples

`examples/` has one program per concept: `saxpy`, `reduction`, `compaction`, `features`, `errors`, `class_lambda`
and `async`. Build them with `-DVOLT_BUILD_EXAMPLES=ON`.

## Building and using VOLT

```cmake
add_subdirectory(VOLT)                      # or find_package(VOLT) after installing it
target_link_libraries(myapp PRIVATE VOLT::volt)
```

Every target that includes VOLT, directly or through another library's headers, must link `VOLT::volt`: files
compiled with different settings would otherwise disagree on VOLT's backends (a file compiled without the OpenMP
flags of an OpenMP VOLT does not compile).

| CMake option | Default | |
| --- | --- | --- |
| `VOLT_WITH_OPENMP` | `ON` | VOLT's host-thread backend |
| `VOLT_WITH_KOKKOS` | `AUTO` | The GPU backend: `ON`, `OFF`, or `AUTO` (when `find_package(Kokkos)` finds it; set `Kokkos_ROOT`) |
| `VOLT_BUILD_EXAMPLES` | `OFF` | Build `examples/` |
| `VOLT_BUILD_REGRESSION_TESTS` | `OFF` | Build the THUNDER regression cases |

VOLT starts Kokkos when it first needs it and finalizes it at exit (`VOLT::Finalize()` finalizes it earlier, e.g.
before `MPI_Finalize` with HIP); a program never calls `Kokkos::initialize`.

## Tests

The regression tests run with [THUNDER](https://github.com/maormizrachi/THUNDER) (a submodule):

```bash
git submodule update --init regression_tests/THUNDER
./regression_tests/run_all.sh --list-tests
./regression_tests/run_all.sh
./regression_tests/run_all.sh --with-kokkos --kokkos-root /path/to/kokkos
```

They check `VOLT::vector`'s semantics, that every backend gives the same results (bit for bit on the host, for any
number of threads), failures, configuration and asynchronous loops.
