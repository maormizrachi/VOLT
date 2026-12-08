// An asynchronous loop: on a device, ForAsync returns at once and the host works until the event is ready.
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t n = 1 << 22;
    VOLT::vector<double> photons(n, 1.0);
    VOLT::Event done = VOLT::ForAsync(n, VOLT_LAMBDA(std::size_t i) { photons[i] = VOLT::Exp(-photons[i]); });

    std::size_t polls = 0;
    while(not done.Ready())
        ++polls; // MPI progress would go here
    done.Wait();
    std::printf("photons[0] = %.6f after %zu polls\n", photons[0], polls);
    return photons[0] > 0.3678 and photons[0] < 0.3679 ? 0 : 1;
}
