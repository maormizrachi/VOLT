// A prefix sum (scan) tells every item where to write: here, keeping only the positive values, in order.
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t n = 100000;
    VOLT::vector<double> values(n);
    VOLT_FOR(n, i) { values[i] = (i % 3 == 0) ? -1.0 : static_cast<double>(i); };

    // 1 for every kept item; the scan turns the flags into positions and returns how many are kept
    VOLT::vector<std::size_t> position(n);
    VOLT_FOR(n, i) { position[i] = values[i] > 0 ? 1 : 0; };
    const std::size_t kept = VOLT::ExclusiveScan(position);

    VOLT::vector<double> positive(kept);
    VOLT_FOR(n, i)
    {
        if(values[i] > 0)
            positive[position[i]] = values[i];
    };

    std::printf("kept %zu of %zu; first %g, last %g\n", kept, n, positive[0], positive[kept - 1]);
    return kept == n - (n + 2) / 3 and positive[0] == 1.0 ? 0 : 1;
}
