// An asynchronous loop: on a device, ForAsync returns at once and the host works until the event is ready.
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t n = 1 << 22;
    VOLT::vector<double> values(n, 1.0);
    VOLT::Event done = VOLT::ForAsync(n, VOLT_LAMBDA(std::size_t i) { values[i] = VOLT::Exp(-values[i]); });

    std::size_t polls = 0;
    while(not done.Ready())
        ++polls; // MPI progress would go here
    done.Wait();
    std::printf("values[0] = %.6f after %zu polls\n", values[0], polls);
    return values[0] > 0.3678 and values[0] < 0.3679 ? 0 : 1;
}
