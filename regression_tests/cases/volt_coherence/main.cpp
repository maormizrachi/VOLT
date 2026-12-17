// Copies between the host and the device happen only when needed (counted by the runtime). Where the device shares
// the host's memory, there are none at all.
#include <utility>
#include <vector>
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

namespace
{
VOLT::detail::CopyCounts Since(const VOLT::detail::CopyCounts &start)
{
    const VOLT::detail::CopyCounts now = VOLT::detail::Copies();
    return VOLT::detail::CopyCounts{now.uploads - start.uploads, now.downloads - start.downloads,
                                    now.uploadBytes - start.uploadBytes, now.downloadBytes - start.downloadBytes};
}
} // namespace

int main()
{
    Report report;
    const bool separate = VOLT_SEPARATE_DEVICE != 0;
    const std::size_t n = 100000;
    for(VOLT::Backend backend : {VOLT::Backend::Device, VOLT::Backend::OpenMP})
    {
        VOLT::SetExecution("test", backend, 4);
        const bool copies = separate and backend == VOLT::Backend::Device and VOLT::HasKokkos();
        const std::string name = VOLT::BackendName(backend);
        VOLT::vector<double> x(n, 1.0), y(n, VOLT::uninitialized);

        auto start = VOLT::detail::Copies();
        {
            VOLT::Stage stage("test");
            auto in = stage.Read(x);
            auto out = stage.Write(y); // undefined: not uploaded
            stage.For(n, VOLT_LAMBDA(std::size_t i) { out[i] = 2.0 * in[i]; });
            auto again = stage.Read(x); // already on the device
            auto twice = stage.Write(y);
            stage.For(n, VOLT_LAMBDA(std::size_t i) { twice[i] += again[i]; });
        }
        auto counts = Since(start);
        report.Check(name + "_read_uploads_once_undefined_never",
                     counts.uploads == (copies ? 1u : 0u) and counts.downloads == 0);

        start = VOLT::detail::Copies();
        const double x0 = std::as_const(x)[0]; // Read left the host's copy current
        counts = Since(start);
        report.Check(name + "_read_keeps_host_current", x0 == 1.0 and counts.downloads == 0);

        start = VOLT::detail::Copies();
        const double y0 = std::as_const(y)[0], yLast = std::as_const(y)[n - 1];
        counts = Since(start);
        report.Check(name + "_output_comes_back_once", y0 == 3.0 and yLast == 3.0 and
                                                           counts.downloads == (copies ? 1u : 0u) and
                                                           counts.downloadBytes == (copies ? n * sizeof(double) : 0u));

        start = VOLT::detail::Copies();
        x[5] = 4.0; // a host write: the next Read uploads again
        y.clear();  // y is filled anew: undefined, so not uploaded
        y.resize(n, VOLT::uninitialized);
        {
            VOLT::Stage stage("test");
            auto in = stage.Read(x);
            auto out = stage.Write(y);
            stage.For(n, VOLT_LAMBDA(std::size_t i) { out[i] = in[i]; });
        }
        counts = Since(start);
        report.Check(name + "_host_change_reuploads_cleared_does_not", counts.uploads == (copies ? 1u : 0u) and
                                                                      y[5] == 4.0);

        // Growing undefined elements keeps them undefined; a host write to one makes them defined
        start = VOLT::detail::Copies();
        VOLT::vector<double> grown;
        grown.resize(n / 2, VOLT::uninitialized);
        grown.resize(n, VOLT::uninitialized);
        {
            VOLT::Stage stage("test");
            auto out = stage.Write(grown);
            stage.For(n, VOLT_LAMBDA(std::size_t i) { out[i] = 1.0; });
        }
        VOLT::vector<double> touched(n, VOLT::uninitialized);
        touched[0] = 7.0;
        {
            VOLT::Stage stage("test");
            auto in = stage.Read(touched);
            auto out = stage.Write(grown);
            stage.For(1, VOLT_LAMBDA(std::size_t i) { out[i] = in[i]; });
        }
        counts = Since(start);
        report.Check(name + "_grown_undefined_touched_defined", counts.uploads == (copies ? 1u : 0u) and
                                                                std::as_const(grown)[0] == 7.0 and
                                                                std::as_const(grown)[n - 1] == 1.0);
    }

    // A vector a device loop wrote grows on the device: no copies, and the next loop sees its elements
    {
        VOLT::SetExecution("test", VOLT::Backend::Device);
        VOLT::vector<double> pool(n, VOLT::uninitialized);
        {
            VOLT::Stage stage("test");
            auto out = stage.Write(pool);
            stage.For(n, VOLT_LAMBDA(std::size_t i) { out[i] = static_cast<double>(i); });
        }
        const auto start = VOLT::detail::Copies();
        pool.resize(3 * n, VOLT::uninitialized);
        {
            VOLT::Stage stage("test");
            auto values = stage.Write(pool);
            stage.For(n, VOLT_LAMBDA(std::size_t i) { values[2 * n + i] = values[i] + 1.0; });
        }
        const auto counts = Since(start);
        const VOLT::vector<double> &grown = pool;
        report.Check("device_vector_grows_on_device", counts.uploads == 0 and counts.downloads == 0 and
                                                          grown[n - 1] == double(n - 1) and grown[3 * n - 1] == double(n));
    }

    // Overwrite uploads nothing, even of elements the host defined; CopyPrefixToHost brings back only its prefix
    {
        VOLT::SetExecution("test", VOLT::Backend::Device);
        const bool copies = separate and VOLT::HasKokkos();
        const std::size_t count = 1000;
        VOLT::vector<double> buffer(n, -1.0);
        const auto start = VOLT::detail::Copies();
        {
            VOLT::Stage stage("test");
            double *out = stage.Overwrite(buffer);
            stage.For(count, VOLT_LAMBDA(std::size_t i) { out[i] = static_cast<double>(i); });
        }
        buffer.CopyPrefixToHost(count);
        const VOLT::vector<double> &read = buffer;
        const bool right = read[0] == 0.0 and read[count - 1] == double(count - 1);
        const auto counts = Since(start);
        report.Check("overwrite_uploads_nothing_prefix_comes_back",
                     right and counts.uploads == 0 and counts.downloads == (copies ? 1u : 0u) and
                         counts.downloadBytes == (copies ? count * sizeof(double) : 0u));
    }

    // Host threads index a vector a device loop wrote: it comes back once, and every thread sees its elements
    {
        VOLT::SetExecution("test", VOLT::Backend::Device);
        VOLT::vector<double> w(n, VOLT::uninitialized);
        {
            VOLT::Stage stage("test");
            auto out = stage.Write(w);
            stage.For(n, VOLT_LAMBDA(std::size_t i) { out[i] = static_cast<double>(i); });
        }
        VOLT::SetExecution("host", VOLT::Backend::OpenMP, 8);
        const auto start = VOLT::detail::Copies();
        const VOLT::vector<double> &read = w;
        std::vector<double> seen(n, -1.0);
        VOLT::HostParallelFor("host", n, [&](std::size_t i) { seen[i] = read[i]; });
        bool right = true;
        for(std::size_t i = 0; i < n; ++i)
            right = right and seen[i] == static_cast<double>(i);
        const auto counts = Since(start);
        report.Check("host_threads_bring_back_once", right and counts.downloads == (separate and VOLT::HasKokkos() ? 1u : 0u));
    }

    // Switching a feature from the device to the host's threads brings a device-written vector back once
    VOLT::vector<double> z(n, VOLT::uninitialized);
    VOLT::SetExecution("test", VOLT::Backend::Device);
    {
        VOLT::Stage stage("test");
        auto w = stage.Write(z);
        stage.For(n, VOLT_LAMBDA(std::size_t i) { w[i] = 5.0; });
    }
    auto start = VOLT::detail::Copies();
    VOLT::SetExecution("test", VOLT::Backend::OpenMP, 4);
    {
        VOLT::Stage stage("test");
        auto w = stage.Write(z);
        stage.For(n, VOLT_LAMBDA(std::size_t i) { w[i] += 1.0; });
    }
    auto counts = Since(start);
    const bool copies = separate and VOLT::HasKokkos();
    report.Check("device_to_host_switch", counts.downloads == (copies ? 1u : 0u) and z[n - 1] == 6.0);
    return report.Finish();
}
