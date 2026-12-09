// Asynchronous loops and range copies: results are current after Wait (or at the first host access); a range copy
// moves only its elements and makes its destination current.
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

int main()
{
    Report report;
    for(VOLT::Backend backend : {VOLT::Backend::Serial, VOLT::Backend::OpenMP, VOLT::Backend::Device})
    {
        VOLT::SetExecution("test", backend, 4);
        const std::string name = VOLT::BackendName(backend);
        const std::size_t n = 1 << 20;
        VOLT::vector<double> values(n, 2.0);
        {
            VOLT::Stage stage("test");
            auto v = stage.Write(values);
            VOLT::Event done = stage.ForAsync(n, VOLT_LAMBDA(std::size_t i) { v[i] = v[i] * v[i]; });
            while(not done.Ready())
            {
            }
            done.Wait();
        }
        report.Check(name + "_result_after_wait", values[0] == 4.0 and values[n - 1] == 4.0);

        // Without Wait, host access waits for the loop
        VOLT::vector<double> squares(n, VOLT::uninitialized);
        {
            VOLT::Stage stage("test");
            auto v = stage.Read(values);
            auto s = stage.Write(squares);
            stage.ForAsync(n, VOLT_LAMBDA(std::size_t i) { s[i] = v[i] * v[i]; });
        }
        report.Check(name + "_host_access_waits", squares[12345] == 16.0);

        // A wave: the device fills a message buffer; the first `count` elements go to the host on the copy stream
        // while the next loop runs; then the host fills an incoming buffer that goes back to the device
        VOLT::vector<double> outgoing(n, VOLT::uninitialized, VOLT::Memory::Pinned), incoming(n, 0.0, VOLT::Memory::Pinned);
        VOLT::vector<double> other(n, 1.0);
        const std::size_t count = 1000;
        VOLT::Stage stage("test");
        auto out = stage.Write(outgoing);
        stage.For(n, VOLT_LAMBDA(std::size_t i) { out[i] = static_cast<double>(i); });
        VOLT::Event sent = outgoing.CopyToHostAsync(0, count);
        auto o = stage.Write(other);
        stage.For(n, VOLT_LAMBDA(std::size_t i) { o[i] += 1.0; });
        sent.Wait();
        const VOLT::vector<double> &received = outgoing;
        report.Check(name + "_range_to_host", received[0] == 0.0 and received[count - 1] == double(count - 1));
        for(std::size_t i = 0; i < count; ++i)
            incoming[i] = 10.0 + double(i);
        incoming.CopyToDeviceAsync(0, count);
        auto inDevice = stage.Read(incoming);
        VOLT::vector<double> sum(count, VOLT::uninitialized);
        auto s = stage.Write(sum);
        stage.For(count, VOLT_LAMBDA(std::size_t i) { s[i] = inDevice[i] + 1.0; });
        report.Check(name + "_range_to_device", sum[0] == 11.0 and sum[count - 1] == 10.0 + double(count));
        report.Check(name + "_other_loop", other[n - 1] == 2.0);
    }
    return report.Finish();
}
