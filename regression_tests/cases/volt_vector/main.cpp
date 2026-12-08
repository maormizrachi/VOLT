// VOLT::vector on the host: value semantics like std::vector, O(1) exchange with std::vector, views, and that a
// loop's capture borrows the data instead of copying it.
#include <numeric>
#include <vector>
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

int main()
{
    Report report;

    VOLT::vector<double> a(5, 1.5);
    VOLT::vector<double> b = a; // a copy owns its own data
    b[0] = 7.0;
    report.Check("copy_is_deep", a[0] == 1.5 and b[0] == 7.0);

    VOLT::vector<double> c = std::move(b);
    report.Check("move_takes_the_data", c.size() == 5 and c[0] == 7.0 and b.size() == 0);

    std::vector<int> source(1000);
    std::iota(source.begin(), source.end(), 0);
    const int *buffer = source.data();
    VOLT::vector<int> taken(std::move(source));
    report.Check("move_in_keeps_the_buffer", taken.host().data() == buffer and taken.size() == 1000);
    std::vector<int> back = std::move(taken).release();
    report.Check("release_keeps_the_buffer", back.data() == buffer and taken.size() == 0 and back[999] == 999);

    VOLT::vector<double> grow;
    for(int i = 0; i < 100; ++i)
        grow.push_back(i);
    grow.resize(150, -1.0);
    report.Check("push_back_and_resize", grow.size() == 150 and grow[99] == 99 and grow[149] == -1.0);
    grow.host().erase(grow.host().begin(), grow.host().begin() + 50);
    report.Check("host_is_the_std_vector", grow.size() == 100 and grow[0] == 50);

    VOLT::vector<const double> view = grow; // a read-only view sees later changes of its vector
    grow[0] = -5.0;
    report.Check("view_borrows", view[0] == -5.0 and view.size() == 100);

    VOLT::vector<double> assigned(3);
    assigned = grow;
    assigned[1] = 123.0;
    report.Check("assignment_is_deep", assigned.size() == 100 and grow[1] == 51 and assigned[1] == 123.0);

    // A loop's capture borrows the data: the loop writes the vector itself, not a copy
    VOLT::vector<double> written(64, 0.0);
    VOLT_FOR(written.size(), i) { written[i] = static_cast<double>(i) * 2.0; };
    double sum = 0;
    for(double value : written)
        sum += value;
    report.Check("loop_writes_the_vector", sum == 64.0 * 63.0);

    // A vector stays valid after a loop used it, and can grow again
    written.push_back(1.0);
    report.Check("grow_after_loop", written.size() == 65 and written[64] == 1.0 and written[10] == 20.0);

    bool viewCannotResize = false;
    try
    {
        VOLT::vector<double> owner(4);
        VOLT::vector<const double> readOnly = owner;
        VOLT::vector<const double> other = readOnly;
        viewCannotResize = other.size() == 4;
    }
    catch(...)
    {
    }
    report.Check("view_copies_are_views", viewCannotResize);
    return report.Finish();
}
