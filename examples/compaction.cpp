// Compaction: count, prefix sum, scatter (the pattern of variable-size outputs on the device)
#include <cstdio>
#include "VOLT/VOLT.hpp"

int main()
{
    const std::size_t n = 100000;
    VOLT::vector<int> values(n);
    for(std::size_t i = 0; i < n; ++i)
        values[i] = int(i % 10);

    VOLT::Stage stage("example.compaction");
    auto v = stage.Read(values);
    VOLT::vector<std::size_t> offsets(n, VOLT::uninitialized);
    auto keep = stage.Write(offsets);
    stage.For(n, VOLT_LAMBDA(std::size_t i) { keep[i] = v[i] < 3 ? 1 : 0; });
    const std::size_t kept = stage.ExclusiveScan(offsets);

    VOLT::vector<int> compact(kept, VOLT::uninitialized);
    auto out = stage.Write(compact);
    auto at = stage.Read(offsets);
    stage.For(n, VOLT_LAMBDA(std::size_t i) {
        if(v[i] < 3)
            out[at[i]] = v[i];
    });
    std::printf("kept %zu of %zu (expected %zu); compact[5] = %d\n", kept, n, 3 * n / 10, compact[5]);
    return kept == 3 * n / 10 ? 0 : 1;
}
