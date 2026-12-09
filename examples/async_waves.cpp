// Waves: while the device runs wave k+1, wave k's outgoing items go to the host on the copy stream (a Monte Carlo
// transport pattern). The buffers are pinned so the copies overlap; the host polls instead of blocking. Each wave
// fills its buffer anew: clear() and resize(n, VOLT::uninitialized) make it undefined, so it is never uploaded.
#include <cstdio>
#include <utility>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t items = 1 << 20, outgoing = 4096, waves = 8;
    VOLT::vector<double> state(items, 1.0);
    VOLT::vector<double> buffers[2] = {VOLT::vector<double>(items, 0.0, VOLT::Memory::Pinned),
                                       VOLT::vector<double>(items, 0.0, VOLT::Memory::Pinned)};
    VOLT::Event sent[2];
    double received = 0;

    VOLT::Stage stage("example.waves");
    for(std::size_t wave = 0; wave < waves; ++wave)
    {
        VOLT::vector<double> &buffer = buffers[wave % 2];
        sent[wave % 2].Wait(); // the buffer's previous copy is done before the loop overwrites it
        buffer.clear();
        buffer.resize(items, VOLT::uninitialized);
        auto s = stage.Write(state);
        auto out = stage.Write(buffer);
        stage.For(items, VOLT_LAMBDA(std::size_t i) {
            s[i] *= 1.0001;
            out[i] = s[i];
        });
        sent[wave % 2] = buffer.CopyToHostAsync(0, outgoing);
        if(wave > 0) // the previous wave's items: the copy overlapped this wave's loop
        {
            VOLT::vector<double> &previous = buffers[(wave - 1) % 2];
            while(not sent[(wave - 1) % 2].Ready())
            {
            }
            received += std::as_const(previous)[outgoing - 1];
        }
    }
    sent[(waves - 1) % 2].Wait();
    received += std::as_const(buffers[(waves - 1) % 2])[outgoing - 1];
    std::printf("received %.6f from %zu waves\n", received, waves);
    return 0;
}
