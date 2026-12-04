// CPU tests of the presolve: dependent constraint rows (problem/presolve.h), the reductions and the postsolve
// (presolve/presolve.h); no GPU needed
#include <gtest/gtest.h>

#include "presolve_test.hpp"
#include "presolve_reductions_test.hpp"

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
