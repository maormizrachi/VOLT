// Failures: the lowest failing item is reported whatever the backend; the serial backend stops there, as a plain
// loop that throws would; host loops rethrow the exception of their lowest failing item.
#include <stdexcept>
#include <string>
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

namespace
{
enum Code : unsigned
{
    Negative = 3,
    TooLarge = 9
};

// Runs a loop that fails at items 7001 (Negative) and 5003 (TooLarge); returns the error and how many items ran
VOLT::LoopError Fail(std::size_t &ran)
{
    const std::size_t n = 20000;
    VOLT::vector<double> values(n, 1.0);
    values[7001] = -1.0;
    values[5003] = 1e30;
    VOLT::vector<int> visited(n, 0);
    try
    {
        VOLT_FOR("test", n, i)
        {
            visited[i] = 1;
            VOLT_REQUIRE(values[i] >= 0, Negative);
            VOLT_REQUIRE(values[i] < 1e20, TooLarge);
        };
    }
    catch(const VOLT::LoopError &error)
    {
        ran = 0;
        for(int v : visited)
            ran += static_cast<std::size_t>(v);
        return error;
    }
    throw std::logic_error("the loop did not fail");
}
} // namespace

int main()
{
    Report report;
    std::size_t ran = 0;

    VOLT::SetExecution("test", VOLT::Backend::Serial);
    VOLT::LoopError serial = Fail(ran);
    report.Check("serial_lowest_item", serial.index() == 5003 and serial.code() == TooLarge);
    report.Check("serial_stops_at_failure", ran == 5004);
    report.Check("message_names_the_loop", std::string(serial.what()).find("main.cpp") != std::string::npos);

    for(VOLT::Backend backend : {VOLT::Backend::OpenMP, VOLT::Backend::Device})
    {
        VOLT::SetExecution("test", backend, 4);
        VOLT::LoopError error = Fail(ran);
        const std::string name = VOLT::BackendName(backend);
        report.Check(name + "_lowest_item", error.index() == 5003 and error.code() == TooLarge);
        report.Check(name + "_runs_every_item", ran == 20000);
    }

    for(VOLT::Backend backend : {VOLT::Backend::Serial, VOLT::Backend::OpenMP})
    {
        VOLT::SetExecution("test", backend, 4);
        std::string message;
        try
        {
            VOLT::HostFor("test", 10000, [](std::size_t i) {
                if(i == 777 or i == 9999 or i == 4096)
                    throw std::runtime_error("item " + std::to_string(i));
            });
        }
        catch(const std::runtime_error &error)
        {
            message = error.what();
        }
        report.Check(std::string("hostfor_") + VOLT::BackendName(backend) + "_lowest_exception", message == "item 777");
    }

    // A loop that does not fail throws nothing, and the next loop starts clean
    bool clean = true;
    try
    {
        VOLT::vector<double> ok(100, 1.0);
        VOLT_FOR("test", ok.size(), i) { VOLT_REQUIRE(ok[i] > 0, Negative); };
    }
    catch(...)
    {
        clean = false;
    }
    report.Check("no_failure_no_throw", clean);
    return report.Finish();
}
