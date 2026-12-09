// VOLT::vector on the host: value semantics like std::vector, growth, value-initialization, iteration, and that a
// stage's spans are the vector's own elements.
#include <numeric>
#include <utility>
#include <vector>
#include "VOLT/VOLT.hpp"
#include "volt_test.hpp"

namespace
{
struct Defaulted
{
    int status = 7;
    double weight = 0.5;
};
} // namespace

int main()
{
    Report report;

    VOLT::vector<double> a(5, 1.5);
    VOLT::vector<double> b = a; // a copy owns its own elements
    b[0] = 7.0;
    report.Check("copy_is_deep", a[0] == 1.5 and b[0] == 7.0);

    VOLT::vector<double> c = std::move(b);
    report.Check("move_takes_the_elements", c.size() == 5 and c[0] == 7.0 and b.size() == 0);
    b.push_back(3.0); // a moved-from vector is usable again
    report.Check("moved_from_reusable", b.size() == 1 and b[0] == 3.0);

    std::vector<int> source(1000);
    std::iota(source.begin(), source.end(), 0);
    VOLT::vector<int> fromStd(source);
    report.Check("from_std_vector", fromStd.size() == 1000 and fromStd[999] == 999 and fromStd.to_std() == source);

    VOLT::vector<double> grow;
    for(int i = 0; i < 100; ++i)
        grow.push_back(i);
    grow.resize(150, -1.0);
    report.Check("push_back_and_resize", grow.size() == 150 and grow[99] == 99 and grow[149] == -1.0);
    const std::size_t capacity = grow.capacity();
    grow.resize(150 + 150 / 10);
    report.Check("resize_headroom", grow.capacity() == capacity and grow[160] == 0.0);
    grow.resize(100);
    grow.shrink_to_fit();
    report.Check("shrink_to_fit", grow.capacity() == 100 and grow[99] == 99);

    VOLT::vector<double> zeros(1000);
    bool allZero = true;
    for(double value : std::as_const(zeros))
        allZero = allZero and value == 0.0;
    report.Check("value_initialized", allZero);
    VOLT::vector<Defaulted> defaulted(10);
    report.Check("default_member_initializers", defaulted[9].status == 7 and defaulted[9].weight == 0.5);
    defaulted.emplace_back(Defaulted{3, 1.0});
    report.Check("emplace_back", defaulted.size() == 11 and defaulted.back().status == 3);

    VOLT::vector<double> assigned(3);
    assigned = grow;
    assigned[1] = 123.0;
    report.Check("assignment_is_deep", assigned.size() == 100 and grow[1] == 1 and assigned[1] == 123.0);
    assigned.assign(assigned.begin() + 50, assigned.end()); // from its own elements
    report.Check("assign_from_itself", assigned.size() == 50 and assigned[0] == 50);
    assigned.append(grow.begin(), grow.begin() + 3);
    report.Check("append", assigned.size() == 53 and assigned[52] == 2);
    report.Check("equality", VOLT::vector<int>{1, 2, 3} == VOLT::vector<int>{1, 2, 3} and
                                 VOLT::vector<int>{1, 2} != VOLT::vector<int>{1, 3});

    // A stage's span is the vector's elements: the loop writes the vector itself
    VOLT::SetExecution("test", VOLT::Backend::OpenMP, 4);
    VOLT::vector<double> written(64, 0.0);
    {
        VOLT::Stage stage("test");
        auto w = stage.Write(written);
        stage.For(written.size(), VOLT_LAMBDA(std::size_t i) { w[i] = static_cast<double>(i) * 2.0; });
    }
    double sum = 0;
    for(double value : std::as_const(written))
        sum += value;
    report.Check("loop_writes_the_vector", sum == 64.0 * 63.0);
    written.push_back(1.0);
    report.Check("grow_after_loop", written.size() == 65 and written[64] == 1.0 and written[10] == 20.0);

    bool outOfRange = false;
    try
    {
        (void)written.at(65);
    }
    catch(const std::out_of_range &)
    {
        outOfRange = true;
    }
    report.Check("at_checks", outOfRange);
    return report.Finish();
}
