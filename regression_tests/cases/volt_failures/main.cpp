// Failures: HostParallelFor rethrows the exception of its lowest failing item, whatever the thread count.
#include <stdexcept>
#include <string>
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

int main()
{
    Report report;
    for(VOLT::Backend backend : {VOLT::Backend::Serial, VOLT::Backend::OpenMP})
    {
        VOLT::SetExecution("test", backend, 4);
        std::string message;
        try
        {
            VOLT::HostParallelFor("test", 10000, [](std::size_t i) {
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
    return report.Finish();
}
