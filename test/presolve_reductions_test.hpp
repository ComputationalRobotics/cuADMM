/*

    presolve_reductions_test.hpp

    CPU tests of the presolve of cuADMM (presolve/presolve.h): every reduction on a small problem with a known
    primal-dual optimum (X*, y*, S*), built so that C = A'y* + S* and b = A(X*) with X* S* = 0. The optimum restricted
    to the reduced problem must satisfy the reduced KKT conditions (the reduction transformed the data consistently),
    and the reduced optimum lifted back must satisfy those of the problem as read, with S* semidefinite up to the
    dual recovery's delta (the postsolve is right).

*/

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <tuple>
#include <vector>

#include "cuadmm/problem.h"
#include "presolve/exact.h"
#include "presolve/presolve.h"
#include "presolve/presolve_internal.h"

namespace presolve_reductions_test
{

using cuadmm::ConeKind;
using cuadmm::ConeSpec;
using cuadmm::ProblemData;
namespace ps = cuadmm::presolve;
using i64 = std::int64_t;

struct E
{
    int blk;
    i64 i, j; // PSD: matrix entry (i, j) = (j, i) = v; vector blocks: index i
    double v;
};

struct Builder
{
    std::vector<ConeSpec> cones;
    std::vector<i64> off;
    i64 len = 0;
    std::vector<std::vector<E>> rows;
    int block(ConeKind k, i64 n)
    {
        ConeSpec c;
        c.kind = k;
        c.size = n;
        cones.push_back(c);
        off.push_back(len);
        len += k == ConeKind::Psd ? n * (n + 1) / 2 : n;
        return static_cast<int>(cones.size()) - 1;
    }
    void row(std::vector<E> e) { rows.push_back(std::move(e)); }
    // svec position and value of a matrix entry
    std::pair<i64, double> pos(const E &e) const
    {
        if (cones[std::size_t(e.blk)].kind != ConeKind::Psd)
            return {off[std::size_t(e.blk)] + e.i, e.v};
        const i64 i = std::min(e.i, e.j), j = std::max(e.i, e.j);
        return {off[std::size_t(e.blk)] + j * (j + 1) / 2 + i, i == j ? e.v : e.v * std::sqrt(2.0)};
    }
    // a vector of per-block dense matrices / vectors -> svec
    std::vector<double> vec(const std::vector<std::vector<double>> &blocks) const
    {
        std::vector<double> x(static_cast<std::size_t>(len), 0.0);
        for (std::size_t k = 0; k < cones.size(); k++)
        {
            const i64 n = cones[k].size;
            const std::vector<double> &B = blocks[k];
            if (cones[k].kind != ConeKind::Psd)
            {
                for (i64 i = 0; i < n; i++)
                    x[std::size_t(off[k] + i)] = B[std::size_t(i)];
                continue;
            }
            for (i64 j = 0; j < n; j++)
                for (i64 i = 0; i <= j; i++)
                    x[std::size_t(off[k] + j * (j + 1) / 2 + i)] = i == j ? B[std::size_t(i + j * n)] : B[std::size_t(i + j * n)] * std::sqrt(2.0);
        }
        return x;
    }
    // the problem with C = A'y + S and b = A(X)
    ProblemData build(const std::vector<double> &X, const std::vector<double> &y, const std::vector<double> &S) const
    {
        ProblemData P;
        const i64 m = static_cast<i64>(rows.size());
        P.At.rows = len;
        P.At.cols = m;
        P.At.colptr.push_back(0);
        std::vector<double> c = S;
        P.b.size = m;
        for (i64 r = 0; r < m; r++)
        {
            std::vector<std::pair<i64, double>> col;
            for (const E &e : rows[std::size_t(r)])
                col.push_back(pos(e));
            std::sort(col.begin(), col.end());
            double br = 0.0;
            for (const auto &q : col)
            {
                P.At.rowind.push_back(q.first);
                P.At.val.push_back(q.second);
                br += q.second * X[std::size_t(q.first)];
                c[std::size_t(q.first)] += q.second * y[std::size_t(r)];
            }
            P.At.colptr.push_back(static_cast<i64>(P.At.rowind.size()));
            if (br != 0.0)
            {
                P.b.index.push_back(r);
                P.b.val.push_back(br);
            }
        }
        P.C.size = len;
        for (i64 q = 0; q < len; q++)
            if (c[std::size_t(q)] != 0.0)
            {
                P.C.index.push_back(q);
                P.C.val.push_back(c[std::size_t(q)]);
            }
        P.cones = cones;
        return P;
    }
};

// min eigenvalue of every PSD block, min entry of every nonnegative block
inline double cone_min(const ProblemData &P, const std::vector<double> &x)
{
    double mn = 0.0;
    i64 off = 0;
    for (const ConeSpec &c : P.cones)
    {
        if (c.kind == ConeKind::Psd)
        {
            std::vector<double> M, w;
            ps::detail::svec_to_dense(c.size, x.data() + off, M);
            ps::detail::sym_eig(static_cast<int>(c.size), M, w, false);
            mn = std::min(mn, w.front());
            off += c.size * (c.size + 1) / 2;
        }
        else
        {
            if (c.kind == ConeKind::Nonnegative)
                for (i64 i = 0; i < c.size; i++)
                    mn = std::min(mn, x[std::size_t(off + i)]);
            off += c.size;
        }
    }
    return mn;
}

struct Check
{
    ps::Result R;
    ps::Iterate lifted;
    ps::LiftInfo info;
};

// presolve; the optimum restricted (reduced KKT) and lifted back (original KKT)
inline Check presolve_and_check(const ProblemData &P, const std::vector<double> &X, const std::vector<double> &y, const std::vector<double> &S,
                                const ps::Options &o = ps::Options())
{
    const ps::Residuals r0 = ps::residuals(P, X, y, S);
    EXPECT_LT(r0.eta(), 1e-14) << "the test problem itself";
    Check c;
    c.R = ps::run(P, o);
    if (!c.R.report.changed)
        return c;
    const ps::Iterate red = c.R.postsolve->restrict(ps::Iterate{X, y, S});
    const ps::Residuals rr = ps::residuals(c.R.reduced, red.X, red.y, red.S);
    EXPECT_LT(rr.eta_p, 1e-13) << "reduced primal residual of the restricted optimum";
    EXPECT_LT(rr.eta_d, 1e-13) << "reduced dual residual of the restricted optimum";
    EXPECT_NEAR(rr.pobj, r0.pobj, 1e-12) << "objective on the face";
    EXPECT_GT(cone_min(c.R.reduced, red.X), -1e-12);
    c.lifted = c.R.postsolve->lift(red.X, red.y, red.S, &c.info);
    const ps::Residuals rl = ps::residuals(P, c.lifted.X, c.lifted.y, c.lifted.S);
    EXPECT_LT(rl.eta_p, 1e-13) << "primal residual of the lifted optimum";
    EXPECT_LT(rl.eta_d, 1e-13) << "dual residual of the lifted optimum";
    EXPECT_LT(rl.eta_g, 1e-13) << "gap of the lifted optimum";
    EXPECT_GT(cone_min(P, c.lifted.X), -1e-12);
    EXPECT_GT(cone_min(P, c.lifted.S), -1e-8) << "the dual slack after the recovery";
    for (std::size_t q = 0; q < X.size(); q++)
        EXPECT_NEAR(c.lifted.X[q], X[q], 1e-12) << "X* lies on the face: the lift reproduces it (entry " << q << ")";
    return c;
}

inline std::vector<double> mat(std::initializer_list<double> v) { return std::vector<double>(v); }

// b_r = 0 exactly (b = A(X*) carries the rounding of the svec products; a facial certificate needs b_r = 0 exactly)
inline void zero_b(ProblemData &P, i64 r)
{
    for (std::size_t q = 0; q < P.b.index.size(); q++)
        if (P.b.index[q] == r)
        {
            P.b.index.erase(P.b.index.begin() + static_cast<std::ptrdiff_t>(q));
            P.b.val.erase(P.b.val.begin() + static_cast<std::ptrdiff_t>(q));
            return;
        }
}

TEST(PresolveExact, ProductDifference)
{
    using cuadmm::presolve::product_difference_sign;
    EXPECT_EQ(product_difference_sign(3.0, 5.0, 5.0, 3.0), 0);
    EXPECT_EQ(product_difference_sign(0.1, 3.0, 0.3, 1.0), 1); // 0.1*3 > 0.3 in binary64 (exactly)
    const double a = 1.0 + 0x1p-52, b = 1.0 - 0x1p-53;
    EXPECT_EQ(product_difference_sign(a, b, 1.0, 1.0), 1);    // a*b = 1 + 2^-53 - 2^-105 > 1, rounds to 1
    EXPECT_EQ(product_difference_sign(1e-200, 1e-200, 1e-200, 1e-200), 0);
    EXPECT_EQ(product_difference_sign(1e-200, 3e-200, 1e-200, 2e-200), 1); // below the double range: rescaled
    cuadmm::presolve::ExactSum s;
    s.add(1e16);
    s.add(1.0);
    s.add(-1e16);
    EXPECT_EQ(s.sign(), 1);
}

TEST(PresolveReductions, NothingToReduce)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 3);
    B.row({{k, 0, 0, 1}, {k, 0, 1, 0.5}, {k, 1, 1, 2}, {k, 0, 2, 1}, {k, 1, 2, 3}, {k, 2, 2, 1}});
    B.row({{k, 0, 0, 2}, {k, 0, 1, 1}, {k, 1, 1, 1}, {k, 0, 2, -1}, {k, 1, 2, 1}, {k, 2, 2, 3}});
    B.row({{k, 0, 0, 1}, {k, 0, 1, -1}, {k, 1, 1, 1}, {k, 0, 2, 2}, {k, 1, 2, 1}, {k, 2, 2, -1}});
    const std::vector<double> X = B.vec({mat({2, 0.1, 0.2, 0.1, 2, 0.3, 0.2, 0.3, 2})});
    const std::vector<double> S = B.vec({mat({0, 0, 0, 0, 0, 0, 0, 0, 0})});
    const std::vector<double> y = {1, 2, 3};
    const ProblemData P = B.build(X, y, S);
    const ps::Result R = ps::run(P, ps::Options());
    EXPECT_FALSE(R.report.changed);
    EXPECT_FALSE(R.report.infeasible);
    EXPECT_EQ(R.report.dependent_core_rows, 3);
    EXPECT_EQ(R.postsolve, nullptr);
}

TEST(PresolveReductions, DuplicateAndDependentRows)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 3), l = B.block(ConeKind::Nonnegative, 2);
    std::vector<E> r0 = {{k, 0, 0, 1}, {k, 0, 1, 2}, {k, 1, 1, 1}, {k, 2, 2, 3}, {l, 0, 0, 1}};
    std::vector<E> r2 = {{k, 0, 0, 2}, {k, 0, 2, 1}, {k, 1, 1, -1}, {k, 2, 2, 1}, {l, 1, 0, 2}};
    std::vector<E> r1 = r0, r3;
    for (E &e : r1)
        e.v *= -3.0; // an exact multiple
    // r3 = r0 + r2 (exact in binary64: small integers)
    std::map<std::tuple<int, i64, i64>, double> sum;
    for (const E &e : r0)
        sum[{e.blk, e.i, e.j}] += e.v;
    for (const E &e : r2)
        sum[{e.blk, e.i, e.j}] += e.v;
    for (const auto &s : sum)
        r3.push_back({std::get<0>(s.first), std::get<1>(s.first), std::get<2>(s.first), s.second});
    B.row(r0);
    B.row(r1);
    B.row(r2);
    B.row(r3);
    B.row({{k, 1, 2, 1}, {l, 1, 0, 1}}); // independent (a private position)
    const std::vector<double> X = B.vec({mat({2, 0.1, 0.2, 0.1, 2, 0.3, 0.2, 0.3, 2}), mat({1, 2})});
    const std::vector<double> S = B.vec({mat({0, 0, 0, 0, 0, 0, 0, 0, 0}), mat({0, 0})});
    const std::vector<double> y = {0, 0, 0, 0, 1.5}; // on the rows of the dependent group the multiplier is 0
    const ProblemData P = B.build(X, y, S);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.duplicate_rows, 1);
    EXPECT_EQ(c.R.report.dependent_rows, 1);
    EXPECT_EQ(c.R.reduced.num_constraints(), 3);
    EXPECT_EQ(c.lifted.y[1], 0.0);
}

TEST(PresolveReductions, SplitBlocks)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 6);
    // components {0, 1} and {4, 5}; index 2: diagonal only (a nonnegative variable); 3: only C_33 >= 0 (fixed at 0)
    B.row({{k, 0, 0, 1}, {k, 1, 1, 1}});
    B.row({{k, 0, 1, 0.5}});
    B.row({{k, 2, 2, 1}, {k, 0, 0, 1}});
    B.row({{k, 4, 5, 1}, {k, 4, 4, 1}});
    B.row({{k, 5, 5, 1}});
    std::vector<double> Xb(36, 0.0), Sb(36, 0.0);
    auto set = [](std::vector<double> &M, int i, int j, double v) {
        M[std::size_t(i + j * 6)] = v;
        M[std::size_t(j + i * 6)] = v;
    };
    set(Xb, 0, 0, 1);
    set(Xb, 1, 1, 1);
    set(Xb, 0, 1, 0.25);
    set(Xb, 2, 2, 2);
    set(Xb, 4, 4, 1);
    set(Xb, 5, 5, 1);
    set(Xb, 4, 5, 0.5);
    set(Sb, 3, 3, 2); // X_33 = 0, C_33 = 2
    const std::vector<double> X = B.vec({Xb}), S = B.vec({Sb});
    const std::vector<double> y = {0.5, -1, 0.25, 2, -0.5};
    const ProblemData P = B.build(X, y, S);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.split_blocks, 1);
    EXPECT_EQ(c.R.report.lp_from_psd, 1);
    EXPECT_EQ(c.R.report.fixed_variables, 1);
    EXPECT_EQ(c.R.report.unused_indices, 0);
    EXPECT_EQ(c.R.report.largest_block_out, 2);
    EXPECT_EQ(c.R.report.blocks_out, 3);
}

// Constraints entirely between index classes (b = 0): removed, the block split (cuSKY's sign symmetry, generalized)
TEST(PresolveReductions, CrossRowsSignSymmetry)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 4);
    B.row({{k, 0, 0, 1}, {k, 1, 1, 1}}); // X_00 + X_11
    B.row({{k, 0, 1, 1}});               // X_01 = b != 0: 0 and 1 in one class
    B.row({{k, 2, 2, 1}, {k, 3, 3, 1}}); // X_22 + X_33
    B.row({{k, 2, 3, 1}, {k, 2, 2, 1}}); // a diagonal entry: 2 and 3 in one class
    B.row({{k, 0, 2, 1}, {k, 1, 3, 1}}); // between the classes {0, 1} and {2, 3}: odd under D = diag(1, 1, -1, -1)
    B.row({{k, 0, 3, 1}, {k, 1, 2, -2}}); // the same
    const std::vector<double> X = B.vec({mat({1, 0.3, 0, 0, 0.3, 1, 0, 0, 0, 0, 2, -0.5, 0, 0, -0.5, 1})});
    const std::vector<double> S(X.size(), 0.0);
    const std::vector<double> y = {1, -0.5, 2, 0.25, 0, 0};
    const ProblemData P = B.build(X, y, S);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.cross_rows, 2);
    EXPECT_EQ(c.R.report.split_blocks, 1);
    EXPECT_EQ(c.R.report.blocks_out, 2);
    EXPECT_EQ(c.R.report.largest_block_out, 2);
    EXPECT_EQ(c.R.report.m_out, 4);
    // without it, the constraints between the classes join them: nothing changes
    ps::Options o;
    o.sign_symmetry = false;
    const ps::Result r = ps::run(P, o);
    EXPECT_FALSE(r.report.changed);
}

// Three classes that no sign symmetry separates (d0 d1 = d1 d2 = d0 d2 = -1 has no solution): the constraint between
// them still vanishes on the block-diagonal part of X
TEST(PresolveReductions, CrossRowsBeyondSignSymmetry)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 3);
    B.row({{k, 0, 0, 1}, {k, 1, 1, 1}, {k, 2, 2, 1}});  // tr X
    B.row({{k, 0, 1, 1}, {k, 1, 2, 1}, {k, 0, 2, 1}});  // X_01 + X_12 + X_02 = 0
    B.row({{k, 0, 0, 1}, {k, 2, 2, -1}});               // X_00 - X_22
    const std::vector<double> X = B.vec({mat({1, 0, 0, 0, 1.5, 0, 0, 0, 0.5})});
    const std::vector<double> S = B.vec({mat({0, 0, 0, 0, 0, 0, 0, 0, 0})});
    const std::vector<double> y = {1, 0, 0.5};
    const ProblemData P = B.build(X, y, S);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.cross_rows, 1);
    EXPECT_EQ(c.R.report.lp_from_psd, 3); // three 1x1 classes: nonnegative variables
    EXPECT_EQ(c.R.report.largest_block_out, 0);
}

// A constraint with a diagonal entry cannot lie between classes: it joins them
TEST(PresolveReductions, CrossRowsKeptWithDiagonal)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 3);
    B.row({{k, 0, 0, 1}, {k, 1, 1, 1}, {k, 2, 2, 1}});
    B.row({{k, 0, 1, 1}, {k, 2, 2, 1}}); // X_01 + X_22: within the classes, 0 and 1 joined
    B.row({{k, 1, 2, 1}, {k, 0, 2, 1}}); // then between {0, 1} and {2}: removed
    const std::vector<double> X = B.vec({mat({1, 0.25, 0, 0.25, 1, 0, 0, 0, 1})});
    const std::vector<double> S = B.vec({mat({0, 0, 0, 0, 0, 0, 0, 0, 0})});
    const std::vector<double> y = {1, -0.5, 0};
    const ProblemData P = B.build(X, y, S);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.cross_rows, 1);
    EXPECT_EQ(c.R.report.largest_block_out, 2);
}

TEST(PresolveReductions, FacialReductionDiagonal)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 3);
    B.row({{k, 0, 0, 1}});                 // X_00 = 0: a certificate
    B.row({{k, 0, 0, 1}, {k, 1, 1, 1}});   // X_00 + X_11 = 1
    B.row({{k, 0, 1, 0.5}, {k, 1, 2, 0.5}}); // X_01 + X_12
    B.row({{k, 2, 2, 1}, {k, 0, 2, 1}});
    const std::vector<double> X = B.vec({mat({0, 0, 0, 0, 1, 0.2, 0, 0.2, 2})});
    const std::vector<double> S = B.vec({mat({3, 0, 0, 0, 0, 0, 0, 0, 0})});
    const std::vector<double> y = {0.7, -0.3, 0.4, 0.9};
    const ProblemData P = B.build(X, y, S);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.fr_rows, 1);
    EXPECT_EQ(c.R.report.fr_psd_dims, 1);
    EXPECT_EQ(c.R.report.largest_block_out, 2);
    EXPECT_EQ(c.info.face_levels, 1);
}

TEST(PresolveReductions, FacialReductionRankOneBasis)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 3);
    B.row({{k, 0, 0, 1}, {k, 1, 1, 1}, {k, 0, 1, -1}}); // <v v', X> = 0, v = (1, -1, 0)
    B.row({{k, 0, 0, 1}, {k, 2, 2, 1}});
    B.row({{k, 1, 2, 0.5}});
    B.row({{k, 1, 1, 1}});
    // X = [[a, a, c], [a, a, c], [c, c, d]]: X v = 0
    const std::vector<double> X = B.vec({mat({1, 1, 0.4, 1, 1, 0.4, 0.4, 0.4, 2})});
    const std::vector<double> S = B.vec({mat({1.5, -1.5, 0, -1.5, 1.5, 0, 0, 0, 0})}); // 1.5 v v'
    const std::vector<double> y = {0.2, 0.5, -0.1, 0.3};
    ProblemData P = B.build(X, y, S);
    zero_b(P, 0);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.fr_rows, 1);
    EXPECT_EQ(c.R.report.fr_psd_dims, 1);
    EXPECT_EQ(c.R.report.fr_basis_faces, 1);
}

TEST(PresolveReductions, FacialReductionNonnegativeVariables)
{
    Builder B;
    const int l = B.block(ConeKind::Nonnegative, 3), k = B.block(ConeKind::Psd, 2);
    B.row({{l, 0, 0, 1}, {l, 1, 0, 2}}); // x0 + 2 x1 = 0
    B.row({{l, 0, 0, 1}, {l, 2, 0, 1}, {k, 0, 0, 1}});
    B.row({{k, 1, 1, 1}, {l, 1, 0, 1}});
    B.row({{k, 0, 1, 0.5}});
    const std::vector<double> X = B.vec({mat({0, 0, 1}), mat({1, 0.1, 0.1, 1})});
    const std::vector<double> S = B.vec({mat({1, 2, 0}), mat({0, 0, 0, 0})});
    const std::vector<double> y = {0.3, 0.1, -0.2, 0.5};
    const ProblemData P = B.build(X, y, S);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.fr_rows, 1);
    EXPECT_EQ(c.R.report.fr_lp_vars, 2);
}

TEST(PresolveReductions, FacialReductionDepthTwo)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 3);
    B.row({{k, 0, 0, 1}});                // X_00 = 0
    B.row({{k, 0, 1, 1}, {k, 1, 1, 1}});  // 2 X_01 + X_11 = 0: indefinite; after X_00 = 0 it reads X_11 = 0
    B.row({{k, 2, 2, 1}});
    B.row({{k, 0, 2, 1}});                // 2 X_02 = 0: emptied by the first face
    B.row({{k, 1, 2, 1}, {k, 2, 2, 1}});
    const std::vector<double> X = B.vec({mat({0, 0, 0, 0, 0, 0, 0, 0, 1})});
    const std::vector<double> S = B.vec({mat({1, 0.5, 0, 0.5, 1, 0, 0, 0, 0})});
    const std::vector<double> y = {0.5, -0.2, 0.7, 0.1, 0.0}; // row 4 becomes a duplicate of row 2 on the face
    const ProblemData P = B.build(X, y, S);
    const Check c = presolve_and_check(P, X, y, S);
    ASSERT_TRUE(c.R.report.changed);
    EXPECT_EQ(c.R.report.fr_depth, 2);
    EXPECT_EQ(c.R.report.fr_rows, 2);
    EXPECT_GE(c.R.report.fr_emptied_rows, 1);
    EXPECT_EQ(c.info.face_levels, 2);
}

// The dual recovery through two levels of faces from an inexact reduced dual, as an ADMM returns one: the reduced S is
// singular on the range of X and the coupling of the inner face to its complement is of the size of the residual; the
// inner multiplier then enters the coupling of the outer face to its complement, so t compounds as delta shrinks.
// lift_scored takes delta from the tolerance and keeps t, the rounding and the cone violation small.
TEST(PresolveReductions, DualRecoveryDeltaFromTolerance)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 4);
    B.row({{k, 0, 0, 1}});               // X_00 = 0
    B.row({{k, 0, 2, 1}, {k, 1, 1, 1}}); // 2 X_02 + X_11 = 0: X_11 = 0 on the first face
    B.row({{k, 2, 2, 1}});
    B.row({{k, 3, 3, 1}});
    B.row({{k, 1, 2, 1}, {k, 2, 3, 1}}); // 2 X_12 + 2 X_23: couples the second face to its complement
    const std::vector<double> X = B.vec({mat({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0.3, 0, 0, 0.3, 1})});
    const std::vector<double> S = B.vec({mat({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})});
    std::vector<double> y = {0.5, -0.2, 0.7, 0.4, 0.1};
    const ProblemData P = B.build(X, y, S);
    const ps::Result R = ps::run(P, ps::Options());
    ASSERT_TRUE(R.report.changed);
    ASSERT_EQ(R.report.fr_depth, 2);
    ASSERT_EQ(R.postsolve->face_levels, 2);
    y[4] += 1e-4; // an inexact dual: the multiplier of the coupling row off by 1e-4
    const ps::Iterate red = R.postsolve->restrict(ps::Iterate{X, y, S});
    ps::LiftInfo fixed, scored;
    R.postsolve->lift(red.X, red.y, red.S, &fixed, 1e-10);
    EXPECT_GT(fixed.t_max, 1e10) << "a fixed small delta: t compounds over the levels";
    const ps::Iterate L = R.postsolve->lift_scored(red.X, red.y, red.S, 1e-4, &scored);
    EXPECT_LT(scored.t_max, 1e5);
    EXPECT_LE(R.postsolve->recovery_violation(scored), 1e-5) << "a tenth of the tolerance";
    EXPECT_LT(scored.rounding, 1e-10);
    // on the problem as read: the dual residual is that of the reduced iterate, S is semidefinite within the violation
    const ps::Residuals rr = ps::residuals(R.reduced, red.X, red.y, red.S), rl = ps::residuals(P, L.X, L.y, L.S);
    EXPECT_NEAR(rl.eta_d * (1.0 + rl.norm_C), rr.eta_d * (1.0 + rr.norm_C), 1e-12);
    EXPECT_GT(cone_min(P, L.S), -1e-5 * (1.0 + rl.norm_C));
    EXPECT_GT(cone_min(P, L.X), -1e-12);
}

TEST(PresolveReductions, FaceBasisRejectedByFill)
{
    // e'Xe = 0 on a 30 x 30 block with X_ii = 1: the face's basis would make every constraint dense
    Builder B;
    const int n = 30;
    const int k = B.block(ConeKind::Psd, n);
    std::vector<E> cert;
    for (int i = 0; i < n; i++)
        for (int j = i; j < n; j++)
            cert.push_back({k, i, j, 1.0});
    B.row(cert);
    for (int i = 0; i < n; i++)
        B.row({{k, i, i, 1.0}});
    // X = I - ee'/n (X e = 0, diag 1 - 1/n), S = ee'... only the reduction counts are tested here
    std::vector<double> Xb(std::size_t(n * n)), Sb(std::size_t(n * n), 0.0);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            Xb[std::size_t(i + j * n)] = (i == j ? 1.0 : 0.0) - 1.0 / n;
    const std::vector<double> X = B.vec({Xb}), S = B.vec({Sb});
    std::vector<double> y(std::size_t(n + 1), 0.0);
    ProblemData P = B.build(X, y, S);
    if (!P.b.index.empty() && P.b.index.front() == 0) // e'X e = 0 exactly (the rounding of the sum aside)
    {
        P.b.index.erase(P.b.index.begin());
        P.b.val.erase(P.b.val.begin());
    }
    const ps::Result R = ps::run(P, ps::Options());
    EXPECT_EQ(R.report.fr_rows, 0);
    EXPECT_GE(R.report.fr_rejected_fill, 1);
}

TEST(PresolveReductions, InfeasibleEmptyRow)
{
    Builder B;
    const int k = B.block(ConeKind::Psd, 2);
    B.row({{k, 0, 0, 1}});
    B.row({});
    const std::vector<double> X = B.vec({mat({1, 0, 0, 1})}), S = B.vec({mat({0, 0, 0, 0})});
    ProblemData P = B.build(X, {1, 0}, S);
    P.b.index.push_back(1);
    P.b.val.push_back(1.0);
    const ps::Result R = ps::run(P, ps::Options());
    EXPECT_TRUE(R.report.infeasible);
    EXPECT_FALSE(R.report.changed);
}

TEST(PresolveReductions, WarmStartRoundTrip)
{
    // restrict o lift is the identity on iterates of the face (the warm start path)
    Builder B;
    const int k = B.block(ConeKind::Psd, 3);
    B.row({{k, 0, 0, 1}, {k, 1, 1, 1}, {k, 0, 1, -1}});
    B.row({{k, 0, 0, 1}, {k, 2, 2, 1}});
    B.row({{k, 1, 2, 0.5}});
    const std::vector<double> X = B.vec({mat({1, 1, 0.4, 1, 1, 0.4, 0.4, 0.4, 2})});
    const std::vector<double> S = B.vec({mat({1.5, -1.5, 0, -1.5, 1.5, 0, 0, 0, 0})});
    const std::vector<double> y = {0.2, 0.5, -0.1};
    ProblemData P = B.build(X, y, S);
    zero_b(P, 0);
    const ps::Result R = ps::run(P, ps::Options());
    ASSERT_TRUE(R.report.changed);
    const ps::Iterate red = R.postsolve->restrict(ps::Iterate{X, y, S});
    const ps::Iterate back = R.postsolve->lift(red.X, red.y, red.S);
    const ps::Iterate red2 = R.postsolve->restrict(back);
    for (std::size_t q = 0; q < red.X.size(); q++)
    {
        EXPECT_NEAR(red2.X[q], red.X[q], 1e-14);
        EXPECT_NEAR(red2.S[q], red.S[q], 1e-13);
    }
    for (std::size_t q = 0; q < red.y.size(); q++)
        EXPECT_EQ(red2.y[q], red.y[q]);
}

} // namespace presolve_reductions_test
