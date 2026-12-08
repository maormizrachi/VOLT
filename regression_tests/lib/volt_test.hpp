/*! \file volt_test.hpp
  \brief The report of a VOLT regression case: named checks, written to volt_metrics.txt ("check <name> <0|1>"
  lines and a final "pass <0|1>"), which regression_checks.sh reads.
*/
#ifndef VOLT_TEST_HPP
#define VOLT_TEST_HPP

#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

class Report
{
public:
    void Check(const std::string &name, bool passed)
    {
        this->checks_.emplace_back(name, passed);
        std::printf("%-60s %s\n", name.c_str(), passed ? "ok" : "FAILED");
    }

    //! \brief Writes volt_metrics.txt; returns the exit code (0 when every check passed)
    int Finish() const
    {
        bool all = not this->checks_.empty();
        std::ofstream metrics("volt_metrics.txt");
        for(const auto &check : this->checks_)
        {
            metrics << "check " << check.first << " " << (check.second ? 1 : 0) << "\n";
            all = all and check.second;
        }
        metrics << "pass " << (all ? 1 : 0) << "\n";
        std::printf("%s\n", all ? "PASS" : "FAIL");
        return all ? 0 : 1;
    }

private:
    std::vector<std::pair<std::string, bool>> checks_;
};

#endif // VOLT_TEST_HPP
