/*

    presolve/presolve.cc

    The reductions (see presolve.h). The working problem keeps A^T in CSC (one column per constraint, sorted svec
    indices) as ProblemData does, and is only copied when a reduction changes it: on a problem where nothing applies
    (the FAU sh2d moment relaxations, for one) the presolve reads the data a few times and allocates per-position
    counters, nothing of the size of A.

    Every reduction that changes the problem appends a Level to the Postsolve record:
      empty rows, duplicate rows, dependent rows   rows removed (y = 0), the vector unchanged
      faces                                        rows removed as facial certificates (y recovered), the PSD blocks
                                                   restricted to their faces (index deletion or an orthonormal basis),
                                                   nonnegative variables fixed to zero, rows emptied by the face
      structure                                    PSD blocks split along the components of their aggregate sparsity,
                                                   unused indices removed, 1x1 components turned into nonnegative
                                                   variables, variables without constraints and a cost >= 0 fixed

*/

#include "presolve/presolve.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <unordered_map>

#include "presolve/exact.h"
#include "presolve/presolve_internal.h"
#include "problem/presolve.h"

namespace cuadmm
{
namespace presolve
{

using namespace detail;

Layout Layout::of(const std::vector<ConeSpec> &cones)
{
    Layout L;
    for (const ConeSpec &c : cones)
    {
        Block b;
        b.kind = c.kind;
        b.n = c.size;
        L.blocks.push_back(b);
    }
    L.finish();
    return L;
}

void Layout::finish()
{
    i64 off = 0;
    for (Block &b : blocks)
    {
        b.offset = off;
        off += b.len();
    }
    vec_len = off;
}

namespace
{

std::string fmt(double v)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2e", v);
    return buf;
}

double eig_cost(const Layout &L)
{
    double c = 0.0;
    for (const Layout::Block &b : L.blocks)
        if (b.kind == ConeKind::Psd)
            c += static_cast<double>(b.n) * static_cast<double>(b.n) * static_cast<double>(b.n);
    return c;
}

i64 largest_block(const Layout &L)
{
    i64 n = 0;
    for (const Layout::Block &b : L.blocks)
        if (b.kind == ConeKind::Psd)
            n = std::max(n, b.n);
    return n;
}

// ------------------------------------------------------------------------------------------- the working problem

struct Work
{
    Layout layout;
    i64 m = 0;
    const i64 *ap = nullptr, *ai = nullptr;
    const double *ax = nullptr;
    std::vector<i64> ap_own, ai_own;
    std::vector<double> ax_own;
    std::vector<double> b;
    std::vector<i64> ci; // C: sorted, merged
    std::vector<double> cx;

    i64 nnz() const { return ap[m]; }
    void adopt(std::vector<i64> &&p, std::vector<i64> &&i, std::vector<double> &&x)
    {
        ap_own = std::move(p);
        ai_own = std::move(i);
        ax_own = std::move(x);
        ap = ap_own.data();
        ai = ai_own.data();
        ax = ax_own.data();
        m = static_cast<i64>(ap_own.size()) - 1;
    }
};

/// the end of the block group of entries [e, end) starting at e: f with idx[f] beyond the block of idx[e]
inline i64 group_end(const Layout &L, const i64 *idx, i64 e, i64 end, int &k)
{
    k = block_at(L, idx[e]);
    const i64 stop = L.blocks[std::size_t(k)].offset + L.blocks[std::size_t(k)].len();
    i64 f = e;
    while (f < end && idx[f] < stop)
        f++;
    return f;
}

void sort_merge(std::vector<std::pair<i64, double>> &v)
{
    std::sort(v.begin(), v.end(), [](const std::pair<i64, double> &a, const std::pair<i64, double> &b) { return a.first < b.first; });
    std::size_t o = 0;
    for (std::size_t i = 0; i < v.size(); i++)
    {
        if (o > 0 && v[o - 1].first == v[i].first)
            v[o - 1].second += v[i].second;
        else
            v[o++] = v[i];
    }
    v.resize(o);
}

// ------------------------------------------------------------------------------------- the generic block transform

struct BlockMap
{
    enum class Kind { Keep, Vector, Psd, Basis, Drop };
    Kind kind = Kind::Keep;
    int new_block = -1; // Keep, Basis
    // Vector: per variable; Psd: per matrix index; the new block (-1: removed) and the local index there
    std::vector<int> tblock;
    std::vector<i64> tlocal;
    // Basis: the rows of T (n_old x n_new) by old index, and whether an old index is a plain unit (exact copy)
    std::vector<i64> trp, trc;
    std::vector<double> trv;
    std::vector<char> unit;
};

/// Maps the entries (sorted global indices of the old layout) into the new layout; `out` sorted and merged.
/// Entries outside the image are appended to *dropped (old global index, value) when given.
void map_entries(const Layout &Lold, const std::vector<BlockMap> &maps, const Layout &Lnew, const i64 *idx, const double *val, i64 cnt,
                 std::vector<std::pair<i64, double>> &out, std::vector<std::pair<i64, double>> *dropped,
                 std::vector<std::pair<i64, double>> &acc)
{
    out.clear();
    bool need_sort = false;
    i64 e = 0;
    while (e < cnt)
    {
        int k = 0;
        const i64 f = group_end(Lold, idx, e, cnt, k);
        const Layout::Block &B = Lold.blocks[std::size_t(k)];
        const BlockMap &M = maps[std::size_t(k)];
        switch (M.kind)
        {
        case BlockMap::Kind::Keep:
        {
            const i64 no = Lnew.blocks[std::size_t(M.new_block)].offset;
            for (i64 q = e; q < f; q++)
                out.emplace_back(no + idx[q] - B.offset, val[q]);
            break;
        }
        case BlockMap::Kind::Drop:
            if (dropped)
                for (i64 q = e; q < f; q++)
                    dropped->emplace_back(idx[q], val[q]);
            break;
        case BlockMap::Kind::Vector:
            for (i64 q = e; q < f; q++)
            {
                const i64 j = idx[q] - B.offset;
                const int nb = M.tblock[std::size_t(j)];
                if (nb < 0)
                {
                    if (dropped)
                        dropped->emplace_back(idx[q], val[q]);
                }
                else
                    out.emplace_back(Lnew.blocks[std::size_t(nb)].offset + M.tlocal[std::size_t(j)], val[q]);
            }
            break;
        case BlockMap::Kind::Psd:
            need_sort = true; // components of one block may go to blocks in another order
            for (i64 q = e; q < f; q++)
            {
                i64 i = 0, j = 0;
                svec_ij(idx[q] - B.offset, i, j);
                const int bi = M.tblock[std::size_t(i)], bj = M.tblock[std::size_t(j)];
                if (bi < 0 || bj < 0 || bi != bj)
                {
                    if (dropped)
                        dropped->emplace_back(idx[q], val[q]);
                    continue;
                }
                const Layout::Block &NB = Lnew.blocks[std::size_t(bi)];
                if (NB.kind == ConeKind::Psd)
                    out.emplace_back(NB.offset + svec_index(M.tlocal[std::size_t(i)], M.tlocal[std::size_t(j)]), val[q]);
                else if (i == j)
                    out.emplace_back(NB.offset + M.tlocal[std::size_t(i)], val[q]);
                else if (dropped)
                    dropped->emplace_back(idx[q], val[q]);
            }
            break;
        case BlockMap::Kind::Basis:
        {
            need_sort = true;
            const Layout::Block &NB = Lnew.blocks[std::size_t(M.new_block)];
            acc.clear();
            double in_max = 0.0;
            for (i64 q = e; q < f; q++)
            {
                i64 i = 0, j = 0;
                svec_ij(idx[q] - B.offset, i, j);
                const double v = val[q];
                in_max = std::max(in_max, std::abs(v));
                if (M.unit[std::size_t(i)] && M.unit[std::size_t(j)])
                {
                    // both indices are untouched units: the value is copied exactly
                    out.emplace_back(NB.offset + svec_index(M.trc[std::size_t(M.trp[std::size_t(i)])], M.trc[std::size_t(M.trp[std::size_t(j)])]), v);
                    continue;
                }
                const double x = i == j ? v : v / kSqrt2; // matrix units
                for (int o = 0; o < (i == j ? 1 : 2); o++)
                {
                    const i64 p = o ? j : i, r = o ? i : j;
                    for (i64 s = M.trp[std::size_t(p)]; s < M.trp[std::size_t(p) + 1]; s++)
                        for (i64 t = M.trp[std::size_t(r)]; t < M.trp[std::size_t(r) + 1]; t++)
                        {
                            const i64 a = M.trc[std::size_t(s)], c = M.trc[std::size_t(t)];
                            if (a <= c)
                                acc.emplace_back(svec_index(a, c), M.trv[std::size_t(s)] * x * M.trv[std::size_t(t)]);
                        }
                }
            }
            sort_merge(acc);
            for (const std::pair<i64, double> &a : acc)
            {
                i64 ii = 0, jj = 0;
                svec_ij(a.first, ii, jj);
                const double sv = ii == jj ? a.second : a.second * kSqrt2;
                if (std::abs(sv) > 1e-14 * in_max) // cancellation in the basis change: below the rounding of the data
                    out.emplace_back(NB.offset + a.first, sv);
            }
            break;
        }
        }
        e = f;
    }
    if (need_sort)
        sort_merge(out);
}

/// Removes the rows marked in `removed` (the vector layout is unchanged): a rows-only level.
void remove_rows(Work &w, const std::vector<char> &removed, Level &lvl)
{
    lvl.before = lvl.after = w.layout;
    lvl.m_before = w.m;
    lvl.rows_only = true;
    lvl.kept.clear();
    std::vector<i64> np(1, 0), ni;
    std::vector<double> nx, nb;
    ni.reserve(std::size_t(w.nnz()));
    nx.reserve(std::size_t(w.nnz()));
    for (i64 j = 0; j < w.m; j++)
    {
        if (removed[std::size_t(j)])
            continue;
        lvl.kept.push_back(j);
        ni.insert(ni.end(), w.ai + w.ap[j], w.ai + w.ap[j + 1]);
        nx.insert(nx.end(), w.ax + w.ap[j], w.ax + w.ap[j + 1]);
        np.push_back(static_cast<i64>(ni.size()));
        nb.push_back(w.b[std::size_t(j)]);
    }
    w.adopt(std::move(np), std::move(ni), std::move(nx));
    w.b = std::move(nb);
}

/// Maps the rows (except `removed`) and C into the new layout. Rows that map to nothing are emptied: removed when
/// b = 0; when one has b != 0 the problem is infeasible: nothing is changed and *infeasible_row is set.
bool apply(Work &w, const std::vector<BlockMap> &maps, const Layout &Lnew, std::vector<char> &removed, Level &lvl, bool record_dropped_c,
           i64 *emptied_count, i64 *infeasible_row)
{
    const i64 m = w.m;
    std::vector<i64> tp(std::size_t(m) + 1, 0), ti;
    std::vector<double> tx;
    ti.reserve(std::size_t(w.nnz()));
    tx.reserve(std::size_t(w.nnz()));
    std::vector<std::pair<i64, double>> out, acc;
    std::vector<i64> emptied;
    for (i64 j = 0; j < m; j++)
    {
        if (!removed[std::size_t(j)])
        {
            map_entries(w.layout, maps, Lnew, w.ai + w.ap[j], w.ax + w.ap[j], w.ap[j + 1] - w.ap[j], out, nullptr, acc);
            if (out.empty())
                emptied.push_back(j);
            for (const std::pair<i64, double> &o : out)
            {
                ti.push_back(o.first);
                tx.push_back(o.second);
            }
        }
        tp[std::size_t(j) + 1] = static_cast<i64>(ti.size());
    }
    for (i64 j : emptied)
        if (w.b[std::size_t(j)] != 0.0)
        {
            *infeasible_row = j;
            return false;
        }
    for (i64 j : emptied)
        removed[std::size_t(j)] = 1;
    if (emptied_count)
        *emptied_count = static_cast<i64>(emptied.size());
    // compact
    lvl.before = w.layout;
    lvl.after = Lnew;
    lvl.m_before = m;
    lvl.rows_only = false;
    lvl.kept.clear();
    std::vector<i64> np(1, 0), ni;
    std::vector<double> nx, nb;
    ni.reserve(ti.size());
    nx.reserve(tx.size());
    for (i64 j = 0; j < m; j++)
    {
        if (removed[std::size_t(j)])
            continue;
        lvl.kept.push_back(j);
        ni.insert(ni.end(), ti.begin() + tp[std::size_t(j)], ti.begin() + tp[std::size_t(j) + 1]);
        nx.insert(nx.end(), tx.begin() + tp[std::size_t(j)], tx.begin() + tp[std::size_t(j) + 1]);
        np.push_back(static_cast<i64>(ni.size()));
        nb.push_back(w.b[std::size_t(j)]);
    }
    std::vector<i64>().swap(ti);
    std::vector<double>().swap(tx);
    // C
    std::vector<std::pair<i64, double>> dropped;
    map_entries(w.layout, maps, Lnew, w.ci.data(), w.cx.data(), static_cast<i64>(w.ci.size()), out, record_dropped_c ? &dropped : nullptr, acc);
    if (record_dropped_c)
        for (const std::pair<i64, double> &d : dropped)
            if (d.second != 0.0)
            {
                lvl.dropped_c_index.push_back(d.first);
                lvl.dropped_c_val.push_back(d.second);
            }
    w.ci.clear();
    w.cx.clear();
    for (const std::pair<i64, double> &o : out)
    {
        w.ci.push_back(o.first);
        w.cx.push_back(o.second);
    }
    w.layout = Lnew;
    w.adopt(std::move(np), std::move(ni), std::move(nx));
    w.b = std::move(nb);
    return true;
}

// ------------------------------------------------------------------------------------------------ empty rows

int reduce_empty(Work &w, Postsolve &ps, Report &rep)
{
    std::vector<char> removed(static_cast<std::size_t>(w.m), 0);
    i64 count = 0;
    for (i64 j = 0; j < w.m; j++)
        if (w.ap[j + 1] == w.ap[j])
        {
            if (w.b[std::size_t(j)] != 0.0)
            {
                rep.infeasible = true;
                rep.infeasible_reason = "a constraint with no entries has b = " + fmt(w.b[std::size_t(j)]) + " (0 = b is infeasible)";
                return -1;
            }
            removed[std::size_t(j)] = 1;
            count++;
        }
    if (count == 0)
        return 0;
    Level lvl;
    lvl.what = "empty rows";
    remove_rows(w, removed, lvl);
    ps.levels.push_back(std::move(lvl));
    rep.empty_rows += count;
    rep.lines.push_back(std::to_string(count) + " empty constraint(s) with b = 0 removed");
    return 1;
}

// -------------------------------------------------------------------------------------------- duplicate rows

std::uint64_t mix(std::uint64_t h, std::uint64_t v)
{
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

int reduce_duplicates(Work &w, Postsolve &ps, Report &rep, const Options &o)
{
    const i64 m = w.m;
    if (m < 2)
        return 0;
    // hash of the pattern and of the ratios to the first entry rounded to 40 bits: exact multiples have bitwise equal
    // ratios (the correctly rounded quotients of equal real numbers); multiples up to the rounding of the data (the
    // sqrt 2 of the svec off-diagonal entries breaks exactness) almost always share the rounded ratios
    std::vector<std::pair<std::uint64_t, i64>> keys;
    keys.reserve(std::size_t(m));
    for (i64 j = 0; j < m; j++)
    {
        const i64 s = w.ap[j], e = w.ap[j + 1];
        if (s == e)
            continue;
        std::uint64_t h = mix(0x51ed270b27a3f5c1ULL, static_cast<std::uint64_t>(e - s));
        const double x0 = w.ax[s];
        for (i64 q = s; q < e; q++)
        {
            int ex = 0;
            const double fr = std::frexp(w.ax[q] / x0, &ex);
            const long long mq = std::llround(std::ldexp(fr, 40));
            h = mix(mix(mix(h, static_cast<std::uint64_t>(w.ai[q])), static_cast<std::uint64_t>(mq)), static_cast<std::uint64_t>(ex + 4096));
        }
        keys.emplace_back(h, j);
    }
    std::sort(keys.begin(), keys.end());
    double b_inf = 0.0;
    for (double v : w.b)
        b_inf = std::max(b_inf, std::abs(v));
    const double b_scale = std::max(1.0, b_inf);
    const double ulp4 = 4.0 * std::numeric_limits<double>::epsilon();
    std::vector<char> removed(std::size_t(m), 0);
    i64 count = 0, exact_count = 0;
    double worst = 0.0;
    std::vector<i64> reps;
    for (std::size_t g = 0; g < keys.size();)
    {
        std::size_t h = g;
        while (h < keys.size() && keys[h].first == keys[g].first)
            h++;
        if (h - g > 1)
        {
            reps.clear();
            for (std::size_t t = g; t < h; t++)
            {
                const i64 j = keys[t].second;
                bool dup = false;
                for (std::size_t ri = 0; ri < reps.size() && ri < 64; ri++)
                {
                    const i64 r = reps[ri];
                    const i64 sj = w.ap[j], sr = w.ap[r], len = w.ap[j + 1] - sj;
                    if (w.ap[r + 1] - sr != len)
                        continue;
                    // a_j = lambda a_r, lambda = x_j0 / x_r0: x_jk x_r0 = x_rk x_j0 for every k, exactly or to 4 ulps
                    bool same = true, exact = true;
                    for (i64 q = 0; q < len && same; q++)
                    {
                        if (w.ai[sj + q] != w.ai[sr + q])
                            same = false;
                        else if (!products_equal(w.ax[sj + q], w.ax[sr], w.ax[sr + q], w.ax[sj]))
                        {
                            exact = false;
                            const double u = w.ax[sj + q] * w.ax[sr], v = w.ax[sr + q] * w.ax[sj];
                            same = std::abs(u - v) <= ulp4 * std::max(std::abs(u), std::abs(v));
                        }
                    }
                    if (!same)
                        continue;
                    const double bj = w.b[std::size_t(j)], br = w.b[std::size_t(r)];
                    double mismatch = 0.0;
                    if (!products_equal(bj, w.ax[sr], br, w.ax[sj]))
                        mismatch = std::abs(bj - br * (w.ax[sj] / w.ax[sr])) / b_scale;
                    if (mismatch > o.consistency_tol)
                    {
                        if (exact && mismatch > 1e3 * o.consistency_tol)
                        {
                            rep.infeasible = true;
                            rep.infeasible_reason = "two constraints are exact multiples of each other with inconsistent right-hand sides (relative mismatch " +
                                                    fmt(mismatch) + ")";
                            return -1;
                        }
                        continue; // kept: the dependent-row detection (or the solver) decides
                    }
                    worst = std::max(worst, mismatch);
                    dup = true;
                    exact_count += exact ? 1 : 0;
                    break;
                }
                if (dup)
                {
                    removed[std::size_t(j)] = 1;
                    count++;
                }
                else
                    reps.push_back(j);
            }
        }
        g = h;
    }
    if (count == 0)
        return 0;
    Level lvl;
    lvl.what = "duplicate rows";
    remove_rows(w, removed, lvl);
    ps.levels.push_back(std::move(lvl));
    rep.duplicate_rows += count;
    rep.duplicate_consistency = std::max(rep.duplicate_consistency, worst);
    rep.lines.push_back(std::to_string(count) + " constraint(s) removed as multiples of another (" + std::to_string(exact_count) +
                        " exact in exact arithmetic, the others to 4 ulps; right-hand sides consistent to " + fmt(worst) + ")");
    return 1;
}

// ---------------------------------------------------------------------------------------------- dependent rows

int reduce_dependent(Work &w, Postsolve &ps, Report &rep, const Options &o)
{
    const i64 m = w.m, n = w.layout.vec_len;
    if (m == 0)
        return 0;
    if (m > std::numeric_limits<std::uint32_t>::max())
    {
        rep.dependent_note = "dependent rows: too many rows for the detection";
        rep.lines.push_back(rep.dependent_note);
        return 0;
    }
    // peeling: a row with a position that no other remaining row touches is in no linear dependency
    std::vector<std::int32_t> cnt(static_cast<std::size_t>(n), 0);
    std::vector<std::uint32_t> xr(static_cast<std::size_t>(n), 0);
    for (i64 j = 0; j < m; j++)
        for (i64 q = w.ap[j]; q < w.ap[j + 1]; q++)
        {
            cnt[std::size_t(w.ai[q])]++;
            xr[std::size_t(w.ai[q])] ^= static_cast<std::uint32_t>(j);
        }
    std::vector<char> alive(static_cast<std::size_t>(m), 1);
    std::vector<i64> queue;
    for (i64 j = 0; j < m; j++)
        for (i64 q = w.ap[j]; q < w.ap[j + 1]; q++)
            if (cnt[std::size_t(w.ai[q])] == 1)
            {
                queue.push_back(j);
                break;
            }
    while (!queue.empty())
    {
        const i64 j = queue.back();
        queue.pop_back();
        if (!alive[std::size_t(j)])
            continue;
        alive[std::size_t(j)] = 0;
        for (i64 q = w.ap[j]; q < w.ap[j + 1]; q++)
        {
            const std::size_t p = std::size_t(w.ai[q]);
            cnt[p]--;
            xr[p] ^= static_cast<std::uint32_t>(j);
            if (cnt[p] == 1 && alive[std::size_t(xr[p])])
                queue.push_back(static_cast<i64>(xr[p]));
        }
    }
    std::vector<i64> core;
    for (i64 j = 0; j < m; j++)
        if (alive[std::size_t(j)])
            core.push_back(j);
    rep.dependent_core_rows = static_cast<i64>(core.size());
    if (core.empty())
    {
        rep.dependent_note = "all " + std::to_string(m) + " rows independent (every row peeled off by a private position; no factorization)";
        rep.lines.push_back(rep.dependent_note);
        return 0;
    }
    // the core: positions renumbered (cnt >= 2 exactly on the positions of the core rows)
    std::vector<std::int32_t> &pos = cnt;
    i64 nc = 0;
    for (i64 p = 0; p < n; p++)
        pos[std::size_t(p)] = cnt[std::size_t(p)] > 0 ? static_cast<std::int32_t>(nc++) : -1;
    std::vector<std::uint32_t>().swap(xr);
    i64 core_nnz = 0;
    for (i64 j : core)
        core_nnz += w.ap[j + 1] - w.ap[j];
    if (nc > std::numeric_limits<int>::max() || core_nnz > std::numeric_limits<int>::max() ||
        static_cast<i64>(core.size()) > std::numeric_limits<int>::max())
    {
        rep.dependent_note = "dependent rows: the core of " + std::to_string(core.size()) + " rows is too large for the detection (32-bit CHOLMOD)";
        rep.lines.push_back(rep.dependent_note);
        return 0;
    }
    const int mc = static_cast<int>(core.size());
    std::vector<int> cp(std::size_t(mc) + 1, 0), ciw;
    std::vector<double> cxw, cb(static_cast<std::size_t>(mc));
    ciw.reserve(static_cast<std::size_t>(core_nnz));
    cxw.reserve(static_cast<std::size_t>(core_nnz));
    for (int c = 0; c < mc; c++)
    {
        const i64 j = core[std::size_t(c)];
        for (i64 q = w.ap[j]; q < w.ap[j + 1]; q++)
        {
            ciw.push_back(pos[std::size_t(w.ai[q])]);
            cxw.push_back(w.ax[q]);
        }
        cp[std::size_t(c) + 1] = static_cast<int>(ciw.size());
        cb[std::size_t(c)] = w.b[std::size_t(j)];
    }
    std::vector<std::int32_t>().swap(cnt);
    problem::PresolveOptions po;
    po.eps = o.regularization;
    po.span_tol = o.span_tol;
    po.consistency_tol = o.consistency_tol;
    po.max_lnz = o.dependent_max_lnz;
    po.relax_on_failure = true;
    const problem::PresolveResult pr = problem::presolve(mc, static_cast<int>(nc), cp.data(), ciw.data(), cxw.data(), cb.data(), po);
    const std::string core_text = std::to_string(mc) + " of " + std::to_string(m) + " rows in the core after peeling";
    if (pr.relaxed || pr.removed_rows == 0)
    {
        rep.dependent_note = core_text + "; " + pr.message.substr(pr.message.rfind("presolve: ") == 0 ? 10 : 0);
        rep.lines.push_back(rep.dependent_note);
        return 0;
    }
    std::vector<char> removed(static_cast<std::size_t>(m), 0);
    for (int r : pr.map.removed)
        removed[std::size_t(core[std::size_t(r)])] = 1;
    Level lvl;
    lvl.what = "dependent rows";
    remove_rows(w, removed, lvl);
    ps.levels.push_back(std::move(lvl));
    rep.dependent_rows += pr.removed_rows;
    rep.dependent_span_residual = pr.span_residual;
    rep.dependent_consistency = pr.consistency_residual;
    rep.dependent_note = core_text + "; " + std::to_string(pr.removed_rows) + " linearly dependent constraint(s) removed (reproduced by the kept rows to " +
                         fmt(pr.span_residual) + ", right-hand sides consistent to " + fmt(pr.consistency_residual) + ")";
    rep.lines.push_back(rep.dependent_note);
    return 1;
}

// ------------------------------------------------------------------------------------------- structure (sparsity)

struct UnionFind
{
    std::vector<i64> parent;
    explicit UnionFind(i64 n) : parent(static_cast<std::size_t>(n)) { std::iota(parent.begin(), parent.end(), 0); }
    i64 find(i64 x)
    {
        while (parent[std::size_t(x)] != x)
        {
            parent[std::size_t(x)] = parent[std::size_t(parent[std::size_t(x)])];
            x = parent[std::size_t(x)];
        }
        return x;
    }
    void unite(i64 a, i64 b)
    {
        a = find(a);
        b = find(b);
        if (a != b)
            parent[std::size_t(std::max(a, b))] = std::min(a, b);
    }
};

/// The index classes of the PSD blocks and the constraints between them.
///
/// For a partition of the indices of every PSD block into classes, the block-diagonal part X~ of a PSD X (the
/// cross-class entries set to 0, a pinching) is PSD: its diagonal blocks are principal submatrices of X. If C and
/// every constraint lie either entirely within the classes or entirely between them with b = 0, X~ is feasible
/// whenever X is, with the same objective, and the constraints between the classes vanish on it: the problem restricted
/// to block-diagonal X without those constraints has the same optimal value, its solutions are solutions of the
/// problem as read (zeros between the classes), and its dual (y = 0 on the removed constraints) is a dual of it with
/// S = C - A'y block-diagonal. Both Slater conditions carry over (the diagonal blocks of a definite matrix are
/// definite).
///
/// The finest such partition is the fixpoint of a union-find: C, and every constraint that cannot lie between the
/// classes (b != 0, a diagonal entry, an entry on a free or nonnegative variable), put the two indices of each of their
/// off-diagonal entries in one class; a constraint with one entry inside a class then lies within the classes and does
/// the same; the constraints left lie entirely between the classes. Without constraints between classes this is the
/// split along the connected components of the aggregate sparsity pattern; the classes of a sign symmetry (cuSKY's
/// sign-symmetry reduction: D X D, D = diag(+-1), maps the problem to itself, a constraint to itself or to its
/// negative) are such a partition, so the fixpoint is at least as fine as theirs.
int reduce_structure(Work &w, Postsolve &ps, Report &rep, bool cross_rows)
{
    const Layout &L = w.layout;
    const int nb = static_cast<int>(L.blocks.size());
    // one union-find over the matrix indices of all PSD blocks: base[k] + i (the root of a class is its smallest index)
    std::vector<i64> base(static_cast<std::size_t>(nb), -1);
    i64 ni = 0;
    for (int k = 0; k < nb; k++)
        if (L.blocks[std::size_t(k)].kind == ConeKind::Psd)
        {
            base[std::size_t(k)] = ni;
            ni += L.blocks[std::size_t(k)].n;
        }
    UnionFind U(ni);
    // f(gi, gj) for the off-diagonal PSD entries of an entry list; returns whether the list has an entry that keeps
    // its constraint within the classes (a diagonal PSD entry or a vector entry)
    auto scan = [&](const i64 *idx, i64 cnt, auto &&f) {
        bool forced = false, stop = false; // f returns false: stop (the result is then incomplete)
        i64 e = 0;
        while (e < cnt && !stop)
        {
            int k = 0;
            const i64 g = group_end(L, idx, e, cnt, k);
            const Layout::Block &B = L.blocks[std::size_t(k)];
            if (B.kind != ConeKind::Psd)
                forced = true;
            else
                for (i64 q = e; q < g; q++)
                {
                    i64 i = 0, j = 0;
                    svec_ij(idx[q] - B.offset, i, j);
                    if (i == j)
                        forced = true;
                    else if (!f(base[std::size_t(k)] + i, base[std::size_t(k)] + j))
                    {
                        stop = true;
                        break;
                    }
                }
            e = g;
        }
        return forced;
    };
    auto unite_all = [&](i64 r) {
        scan(w.ai + w.ap[r], w.ap[r + 1] - w.ap[r], [&](i64 a, i64 b) {
            U.unite(a, b);
            return true;
        });
    };
    scan(w.ci.data(), static_cast<i64>(w.ci.size()), [&](i64 a, i64 b) {
        U.unite(a, b);
        return true;
    });
    std::vector<char> within(static_cast<std::size_t>(w.m), 0); // the constraint lies within the classes
    std::vector<i64> undecided;
    for (i64 r = 0; r < w.m; r++)
    {
        const bool forced = !cross_rows || w.b[std::size_t(r)] != 0.0 ||
                            scan(w.ai + w.ap[r], w.ap[r + 1] - w.ap[r], [](i64, i64) { return true; });
        if (forced)
        {
            within[std::size_t(r)] = 1;
            unite_all(r);
        }
        else
            undecided.push_back(r);
    }
    int rounds = 0;
    for (bool progress = !undecided.empty(); progress;)
    {
        progress = false;
        rounds++;
        std::vector<i64> next;
        for (i64 r : undecided)
        {
            bool inside = false;
            scan(w.ai + w.ap[r], w.ap[r + 1] - w.ap[r], [&](i64 a, i64 b) {
                inside = U.find(a) == U.find(b);
                return !inside;
            });
            if (inside)
            {
                within[std::size_t(r)] = 1;
                unite_all(r);
                progress = true;
            }
            else
                next.push_back(r);
        }
        undecided.swap(next);
        if (progress && rounds >= 1000)
        {
            // no fixpoint within the budget: the constraints left are kept within the classes (a coarser partition)
            for (i64 r : undecided)
            {
                within[std::size_t(r)] = 1;
                unite_all(r);
            }
            undecided.clear();
            progress = false;
        }
    }
    // the check of the three conditions (the reduction is exact when they hold): C within the classes; a constraint
    // kept: every off-diagonal entry within a class; a constraint removed: b = 0, no diagonal or vector entry, every
    // entry between two classes
    scan(w.ci.data(), static_cast<i64>(w.ci.size()), [&](i64 a, i64 b) {
        if (U.find(a) != U.find(b))
            throw std::logic_error("presolve: an entry of C between two index classes");
        return true;
    });
    for (i64 r = 0; r < w.m; r++)
    {
        const bool keep = within[std::size_t(r)] != 0;
        const bool forced = scan(w.ai + w.ap[r], w.ap[r + 1] - w.ap[r], [&](i64 a, i64 b) {
            if ((U.find(a) == U.find(b)) != keep)
                throw std::logic_error("presolve: a constraint with entries both within and between index classes");
            return true;
        });
        if (!keep && (forced || w.b[std::size_t(r)] != 0.0))
            throw std::logic_error("presolve: a constraint between index classes with b != 0 or a diagonal entry");
    }
    const i64 n_cross = static_cast<i64>(undecided.size());

    std::vector<std::vector<char>> has_row(static_cast<std::size_t>(nb)), has_c(static_cast<std::size_t>(nb));
    std::vector<std::vector<double>> cdiag(static_cast<std::size_t>(nb)); // C_pp of PSD blocks, c_j of vector blocks
    for (int k = 0; k < nb; k++)
    {
        const Layout::Block &B = L.blocks[std::size_t(k)];
        has_row[std::size_t(k)].assign(std::size_t(B.n), 0);
        has_c[std::size_t(k)].assign(std::size_t(B.n), 0);
        cdiag[std::size_t(k)].assign(std::size_t(B.n), 0.0);
    }
    auto visit = [&](const i64 *idx, const double *val, i64 cnt, bool is_c) {
        i64 e = 0;
        while (e < cnt)
        {
            int k = 0;
            const i64 f = group_end(L, idx, e, cnt, k);
            const Layout::Block &B = L.blocks[std::size_t(k)];
            std::vector<char> &flag = is_c ? has_c[std::size_t(k)] : has_row[std::size_t(k)];
            for (i64 q = e; q < f; q++)
            {
                if (B.kind == ConeKind::Psd)
                {
                    i64 i = 0, j = 0;
                    svec_ij(idx[q] - B.offset, i, j);
                    flag[std::size_t(i)] = 1;
                    flag[std::size_t(j)] = 1;
                    if (is_c && i == j)
                        cdiag[std::size_t(k)][std::size_t(i)] = val[q];
                }
                else
                {
                    flag[std::size_t(idx[q] - B.offset)] = 1;
                    if (is_c)
                        cdiag[std::size_t(k)][std::size_t(idx[q] - B.offset)] = val[q];
                }
            }
            e = f;
        }
    };
    // the indices the kept constraints and C touch (an index touched only by removed constraints is unused)
    for (i64 j = 0; j < w.m; j++)
        if (within[std::size_t(j)])
            visit(w.ai + w.ap[j], w.ax + w.ap[j], w.ap[j + 1] - w.ap[j], false);
    visit(w.ci.data(), w.cx.data(), static_cast<i64>(w.ci.size()), true);

    // decide
    std::vector<BlockMap> maps(static_cast<std::size_t>(nb));
    Layout Lnew;
    std::vector<LiftPart> parts;
    bool changed = false;
    i64 n_split = 0, n_unused = 0, n_lp = 0, n_fixed = 0, n_unbounded = 0;
    for (int k = 0; k < nb; k++)
    {
        const Layout::Block &B = L.blocks[std::size_t(k)];
        BlockMap &M = maps[std::size_t(k)];
        const std::vector<char> &hr = has_row[std::size_t(k)], &hc = has_c[std::size_t(k)];
        const std::vector<double> &cd = cdiag[std::size_t(k)];
        if (B.kind != ConeKind::Psd)
        {
            // variables without constraints: fixed at 0 when that is optimal (cost >= 0; free: cost 0)
            std::vector<i64> keep;
            for (i64 j = 0; j < B.n; j++)
            {
                const bool fix = !hr[std::size_t(j)] && (B.kind == ConeKind::Nonnegative ? cd[std::size_t(j)] >= 0.0 : cd[std::size_t(j)] == 0.0);
                if (!hr[std::size_t(j)] && !fix)
                    n_unbounded++;
                if (!fix)
                    keep.push_back(j);
            }
            if (static_cast<i64>(keep.size()) == B.n)
            {
                M.kind = BlockMap::Kind::Keep;
                M.new_block = static_cast<int>(Lnew.blocks.size());
                Layout::Block nbk = B;
                Lnew.blocks.push_back(nbk);
                LiftPart part;
                part.kind = LiftPart::Kind::Identity;
                part.dst_block = k;
                part.src_block = M.new_block;
                parts.push_back(part);
                continue;
            }
            changed = true;
            n_fixed += B.n - static_cast<i64>(keep.size());
            M.kind = BlockMap::Kind::Vector;
            M.tblock.assign(std::size_t(B.n), -1);
            M.tlocal.assign(std::size_t(B.n), -1);
            if (!keep.empty())
            {
                const int nbi = static_cast<int>(Lnew.blocks.size());
                Layout::Block nbk;
                nbk.kind = B.kind;
                nbk.n = static_cast<i64>(keep.size());
                Lnew.blocks.push_back(nbk);
                LiftPart part;
                part.kind = LiftPart::Kind::Select;
                part.dst_block = k;
                part.src_block = nbi;
                for (std::size_t a = 0; a < keep.size(); a++)
                {
                    M.tblock[std::size_t(keep[a])] = nbi;
                    M.tlocal[std::size_t(keep[a])] = static_cast<i64>(a);
                    part.idx.push_back(keep[a]);
                }
                parts.push_back(part);
            }
            continue;
        }
        // PSD: the index classes (the root of a class is its smallest index, local to the block)
        const i64 b0 = base[std::size_t(k)];
        auto root = [&](i64 p) { return U.find(b0 + p) - b0; };
        std::vector<i64> comp_size(static_cast<std::size_t>(B.n), 0);
        for (i64 p = 0; p < B.n; p++)
            if (hr[std::size_t(p)] || hc[std::size_t(p)])
                comp_size[std::size_t(root(p))]++;
        // classify the indices: unused, fixed (a 1x1 component with no constraint and C_pp >= 0), LP (1x1), PSD
        std::vector<i64> roots;
        std::vector<i64> lp_idx;
        i64 unused = 0, fixed = 0;
        for (i64 p = 0; p < B.n; p++)
        {
            if (!hr[std::size_t(p)] && !hc[std::size_t(p)])
            {
                unused++;
                continue;
            }
            const i64 r = root(p);
            if (comp_size[std::size_t(r)] == 1)
            {
                if (!hr[std::size_t(p)] && cd[std::size_t(p)] >= 0.0)
                    fixed++;
                else
                    lp_idx.push_back(p);
            }
            else if (r == p)
                roots.push_back(p); // the smallest index of its component (unite keeps the minimum as the root)
        }
        if (unused == 0 && fixed == 0 && lp_idx.empty() && roots.size() == 1)
        {
            M.kind = BlockMap::Kind::Keep;
            M.new_block = static_cast<int>(Lnew.blocks.size());
            Lnew.blocks.push_back(B);
            LiftPart part;
            part.kind = LiftPart::Kind::Identity;
            part.dst_block = k;
            part.src_block = M.new_block;
            parts.push_back(part);
            continue;
        }
        changed = true;
        n_unused += unused;
        n_fixed += fixed;
        n_lp += static_cast<i64>(lp_idx.size());
        if (roots.size() + (lp_idx.empty() ? 0 : 1) > 1)
            n_split++;
        M.kind = BlockMap::Kind::Psd;
        M.tblock.assign(std::size_t(B.n), -1);
        M.tlocal.assign(std::size_t(B.n), -1);
        std::map<i64, int> block_of_root;
        std::map<i64, LiftPart> part_of_root;
        for (i64 r : roots)
        {
            const int nbi = static_cast<int>(Lnew.blocks.size());
            Layout::Block nbk;
            nbk.kind = ConeKind::Psd;
            nbk.n = comp_size[std::size_t(r)];
            Lnew.blocks.push_back(nbk);
            block_of_root[r] = nbi;
            LiftPart part;
            part.kind = LiftPart::Kind::Select;
            part.dst_block = k;
            part.src_block = nbi;
            part_of_root[r] = part;
        }
        for (i64 p = 0; p < B.n; p++)
        {
            if (!hr[std::size_t(p)] && !hc[std::size_t(p)])
                continue;
            const i64 r = root(p);
            if (comp_size[std::size_t(r)] < 2)
                continue;
            LiftPart &part = part_of_root[r];
            M.tblock[std::size_t(p)] = block_of_root[r];
            M.tlocal[std::size_t(p)] = static_cast<i64>(part.idx.size());
            part.idx.push_back(p);
        }
        for (i64 r : roots)
            parts.push_back(part_of_root[r]);
        if (!lp_idx.empty())
        {
            const int nbi = static_cast<int>(Lnew.blocks.size());
            Layout::Block nbk;
            nbk.kind = ConeKind::Nonnegative;
            nbk.n = static_cast<i64>(lp_idx.size());
            Lnew.blocks.push_back(nbk);
            LiftPart part;
            part.kind = LiftPart::Kind::DiagFromLp;
            part.dst_block = k;
            part.src_block = nbi;
            for (std::size_t a = 0; a < lp_idx.size(); a++)
            {
                M.tblock[std::size_t(lp_idx[a])] = nbi;
                M.tlocal[std::size_t(lp_idx[a])] = static_cast<i64>(a);
                part.idx.push_back(lp_idx[a]);
            }
            parts.push_back(part);
        }
    }
    if (!changed && n_cross == 0)
        return 0;
    Lnew.finish();
    Level lvl;
    lvl.what = "structure";
    std::vector<char> removed(static_cast<std::size_t>(w.m), 0);
    for (i64 r : undecided)
        removed[std::size_t(r)] = 1;
    i64 infeasible_row = -1, emptied = 0;
    if (!apply(w, maps, Lnew, removed, lvl, true, &emptied, &infeasible_row) || emptied != 0)
        throw std::logic_error("presolve: a row lost its entries in the structure reduction");
    lvl.parts = std::move(parts);
    ps.levels.push_back(std::move(lvl));
    rep.split_blocks += n_split;
    rep.unused_indices += n_unused;
    rep.lp_from_psd += n_lp;
    rep.fixed_variables += n_fixed;
    rep.cross_rows += n_cross;
    std::ostringstream line;
    line << "structure:";
    if (n_cross)
        line << " " << n_cross << " constraint(s) entirely between index classes (b = 0) removed: they vanish on the block-diagonal part of X ("
             << rounds << " round(s));";
    if (n_split)
        line << " " << n_split << " PSD block(s) split along the components of their aggregate sparsity pattern;";
    if (n_lp)
        line << " " << n_lp << " 1x1 component(s) turned into nonnegative variables;";
    if (n_unused)
        line << " " << n_unused << " unused PSD index(es) removed;";
    if (n_fixed)
        line << " " << n_fixed << " variable(s) without constraints fixed at 0 (cost >= 0);";
    line << " now " << Lnew.blocks.size() << " block(s), largest PSD " << largest_block(Lnew);
    if (n_unbounded)
        line << " (" << n_unbounded << " variable(s) without constraints have a cost that makes the problem unbounded: kept)";
    rep.lines.push_back(line.str());
    return 1;
}

// ------------------------------------------------------------------------------------------------- facial reduction

struct SymEntry
{
    i64 p, q; // p <= q, local matrix indices
    double v; // matrix units
};

/// the entries of a PSD block group of one row in matrix units
void block_entries(const Layout::Block &B, const i64 *idx, const double *val, i64 e, i64 f, std::vector<SymEntry> &out)
{
    out.clear();
    for (i64 q = e; q < f; q++)
    {
        i64 i = 0, j = 0;
        svec_ij(idx[q] - B.offset, i, j);
        out.push_back({i, j, i == j ? val[q] : val[q] / kSqrt2});
    }
}

/// Is the symmetric part (matrix units) sign * semidefinite? Diagonal-only parts are decided exactly by the signs;
/// others by the 2x2 minors and an eigenvalue test on the support (at most max_support indices).
/// Returns 1 (yes), 0 (no), -1 (support too large).
int semidefinite_part(const std::vector<SymEntry> &ents, double sign, int max_support, double tol, bool &diag_only)
{
    diag_only = true;
    std::vector<std::pair<i64, double>> diag;
    for (const SymEntry &e : ents)
    {
        if (e.p == e.q)
        {
            if (e.v * sign <= 0.0)
                return 0;
            diag.emplace_back(e.p, e.v * sign);
        }
        else
            diag_only = false;
    }
    if (diag_only)
        return 1;
    std::sort(diag.begin(), diag.end());
    auto dval = [&](i64 p) -> double {
        auto it = std::lower_bound(diag.begin(), diag.end(), std::make_pair(p, -std::numeric_limits<double>::infinity()));
        return it != diag.end() && it->first == p ? it->second : 0.0;
    };
    for (const SymEntry &e : ents)
        if (e.p != e.q)
        {
            const double a = dval(e.p), c = dval(e.q);
            if (a == 0.0 || c == 0.0 || e.v * e.v > a * c * (1.0 + 1e-12))
                return 0;
        }
    const int s = static_cast<int>(diag.size());
    if (s > max_support)
        return -1;
    std::vector<double> M(std::size_t(s) * std::size_t(s), 0.0), w;
    auto loc = [&](i64 p) { return static_cast<int>(std::lower_bound(diag.begin(), diag.end(), std::make_pair(p, -std::numeric_limits<double>::infinity())) - diag.begin()); };
    for (const SymEntry &e : ents)
    {
        const int a = loc(e.p), c = loc(e.q);
        M[std::size_t(a) + std::size_t(c) * s] = sign * e.v;
        M[std::size_t(c) + std::size_t(a) * s] = sign * e.v;
    }
    sym_eig(s, M, w, false);
    const double big = std::max(std::abs(w.front()), std::abs(w.back()));
    return w.front() >= -tol * big ? 1 : 0;
}

struct FaceComponent
{
    std::vector<i64> idx;          // block indices (sorted)
    i64 r = 0;                     // dimensions removed (rank of the certificate on the component)
    std::vector<double> V, Wc;     // |idx| x (|idx| - r) and |idx| x r (column-major); empty for a deletion
    bool deletion() const { return r == static_cast<i64>(idx.size()); }
    double extra = 0.0;            // nnz(A) growth attributed to the basis change
    std::vector<i64> cands;        // the candidates with a part on it
};

int reduce_faces(Work &w, Postsolve &ps, Report &rep, const Options &o)
{
    const Layout &L = w.layout;
    const i64 m = w.m;
    const int nb = static_cast<int>(L.blocks.size());

    // 1. candidates: b = 0, every part a semidefinite matrix (or nonnegative coefficients) of one sign
    std::vector<i64> cand;
    std::vector<double> cand_sign, cand_scale;
    std::vector<SymEntry> ents;
    int rejected_support = 0;
    for (i64 j = 0; j < m; j++)
    {
        if (w.b[std::size_t(j)] != 0.0 || w.ap[j] == w.ap[j + 1])
            continue;
        double sg = 0.0, nrm2 = 0.0;
        bool ok = true;
        // the sign: the first entry of a nonnegative block or the first diagonal entry of a PSD block
        for (i64 q = w.ap[j]; q < w.ap[j + 1] && sg == 0.0; q++)
        {
            const int k = block_at(L, w.ai[q]);
            const Layout::Block &B = L.blocks[std::size_t(k)];
            if (B.kind == ConeKind::Free)
            {
                ok = false;
                break;
            }
            if (B.kind == ConeKind::Nonnegative)
                sg = w.ax[q] > 0 ? 1.0 : -1.0;
            else
            {
                i64 i = 0, jj = 0;
                svec_ij(w.ai[q] - B.offset, i, jj);
                if (i == jj)
                    sg = w.ax[q] > 0 ? 1.0 : -1.0;
            }
        }
        if (!ok || sg == 0.0)
            continue;
        i64 e = w.ap[j];
        const i64 end = w.ap[j + 1];
        while (e < end && ok)
        {
            int k = 0;
            const i64 f = group_end(L, w.ai, e, end, k);
            const Layout::Block &B = L.blocks[std::size_t(k)];
            if (B.kind == ConeKind::Free)
                ok = false;
            else if (B.kind == ConeKind::Nonnegative)
            {
                for (i64 q = e; q < f && ok; q++)
                    ok = w.ax[q] * sg > 0.0;
            }
            else
            {
                block_entries(B, w.ai, w.ax, e, f, ents);
                bool diag_only = true;
                const int r = semidefinite_part(ents, sg, o.fr_max_support, o.fr_eig_tol, diag_only);
                if (r < 0)
                    rejected_support++;
                ok = r == 1;
            }
            e = f;
        }
        if (!ok)
            continue;
        for (i64 q = w.ap[j]; q < end; q++)
            nrm2 += w.ax[q] * w.ax[q];
        cand.push_back(j);
        cand_sign.push_back(sg);
        cand_scale.push_back(1.0 / std::sqrt(nrm2));
    }
    rep.fr_rejected_support += rejected_support;
    if (cand.empty())
        return 0;

    // 2. per block: the combined certificate M_k = sum_i s_i / ||a_i|| A_i (matrix units), its components and faces;
    // a component too large, or whose basis would fill A beyond the budget, is not substituted and the candidates
    // with a part on it are dropped; repeated until the faces are stable
    std::vector<char> active(cand.size(), 1);
    std::vector<std::vector<FaceComponent>> comps(static_cast<std::size_t>(nb));
    std::vector<std::vector<i64>> fixed_vars(static_cast<std::size_t>(nb));
    int rejected_fill = 0;
    const double allowed_extra = (o.fr_max_fill - 1.0) * static_cast<double>(w.nnz());
    for (int round = 0; round < 50; round++)
    {
        std::vector<std::vector<std::pair<i64, double>>> Mk(static_cast<std::size_t>(nb)); // (svec local, matrix-unit value)
        std::vector<std::vector<std::pair<i64, i64>>> touch(static_cast<std::size_t>(nb)); // (index, candidate)
        for (int k = 0; k < nb; k++)
        {
            comps[std::size_t(k)].clear();
            fixed_vars[std::size_t(k)].clear();
        }
        std::size_t n_active = 0;
        for (std::size_t c = 0; c < cand.size(); c++)
        {
            if (!active[c])
                continue;
            n_active++;
            const i64 j = cand[c];
            const double wgt = cand_sign[c] * cand_scale[c];
            for (i64 q = w.ap[j]; q < w.ap[j + 1]; q++)
            {
                const int k = block_at(L, w.ai[q]);
                const Layout::Block &B = L.blocks[std::size_t(k)];
                const i64 s = w.ai[q] - B.offset;
                if (B.kind == ConeKind::Nonnegative)
                {
                    fixed_vars[std::size_t(k)].push_back(s);
                    continue;
                }
                i64 i = 0, jj = 0;
                svec_ij(s, i, jj);
                Mk[std::size_t(k)].emplace_back(s, wgt * (i == jj ? w.ax[q] : w.ax[q] / kSqrt2));
                touch[std::size_t(k)].emplace_back(i, static_cast<i64>(c));
                if (jj != i)
                    touch[std::size_t(k)].emplace_back(jj, static_cast<i64>(c));
            }
        }
        if (n_active == 0)
            break;
        bool rejected = false;
        std::vector<std::pair<double, std::pair<int, std::size_t>>> basis_list; // (extra per dimension, (block, comp))
        for (int k = 0; k < nb; k++)
        {
            std::vector<i64> &fv = fixed_vars[std::size_t(k)];
            std::sort(fv.begin(), fv.end());
            fv.erase(std::unique(fv.begin(), fv.end()), fv.end());
            if (Mk[std::size_t(k)].empty())
                continue;
            sort_merge(Mk[std::size_t(k)]);
            const Layout::Block &B = L.blocks[std::size_t(k)];
            // components of the pattern of M_k on its support
            std::vector<i64> support;
            for (const std::pair<i64, double> &e : Mk[std::size_t(k)])
            {
                i64 i = 0, jj = 0;
                svec_ij(e.first, i, jj);
                support.push_back(i);
                support.push_back(jj);
            }
            std::sort(support.begin(), support.end());
            support.erase(std::unique(support.begin(), support.end()), support.end());
            auto sloc = [&](i64 p) { return static_cast<i64>(std::lower_bound(support.begin(), support.end(), p) - support.begin()); };
            UnionFind U(static_cast<i64>(support.size()));
            for (const std::pair<i64, double> &e : Mk[std::size_t(k)])
            {
                i64 i = 0, jj = 0;
                svec_ij(e.first, i, jj);
                if (i != jj)
                    U.unite(sloc(i), sloc(jj));
            }
            std::map<i64, std::size_t> comp_of_root;
            std::vector<FaceComponent> &cs = comps[std::size_t(k)];
            for (std::size_t a = 0; a < support.size(); a++)
            {
                const i64 r = U.find(static_cast<i64>(a));
                auto it = comp_of_root.find(r);
                if (it == comp_of_root.end())
                {
                    it = comp_of_root.emplace(r, cs.size()).first;
                    cs.emplace_back();
                }
                cs[it->second].idx.push_back(support[a]);
            }
            std::vector<i64> comp_of_index(static_cast<std::size_t>(B.n), -1);
            for (std::size_t c = 0; c < cs.size(); c++)
                for (i64 p : cs[c].idx)
                    comp_of_index[std::size_t(p)] = static_cast<i64>(c);
            for (const std::pair<i64, i64> &t : touch[std::size_t(k)])
                cs[std::size_t(comp_of_index[std::size_t(t.first)])].cands.push_back(t.second);
            // the faces
            for (std::size_t c = 0; c < cs.size(); c++)
            {
                FaceComponent &F = cs[c];
                std::sort(F.cands.begin(), F.cands.end());
                F.cands.erase(std::unique(F.cands.begin(), F.cands.end()), F.cands.end());
                const i64 s = static_cast<i64>(F.idx.size());
                if (s == 1)
                {
                    F.r = 1; // a positive diagonal: the index is deleted
                    continue;
                }
                if (s > 2 * static_cast<i64>(o.fr_max_support))
                {
                    for (i64 cc : F.cands)
                        active[std::size_t(cc)] = 0;
                    rejected = true;
                    rep.fr_rejected_support++;
                    continue;
                }
                std::vector<double> D(static_cast<std::size_t>(s * s), 0.0), ev;
                for (const std::pair<i64, double> &e : Mk[std::size_t(k)])
                {
                    i64 i = 0, jj = 0;
                    svec_ij(e.first, i, jj);
                    if (comp_of_index[std::size_t(i)] != static_cast<i64>(c))
                        continue;
                    const i64 a = static_cast<i64>(std::lower_bound(F.idx.begin(), F.idx.end(), i) - F.idx.begin());
                    const i64 b2 = static_cast<i64>(std::lower_bound(F.idx.begin(), F.idx.end(), jj) - F.idx.begin());
                    D[std::size_t(a + b2 * s)] = e.second;
                    D[std::size_t(b2 + a * s)] = e.second;
                }
                bool is_diag = true;
                for (i64 a = 0; a < s && is_diag; a++)
                    for (i64 b2 = 0; b2 < s && is_diag; b2++)
                        is_diag = a == b2 || D[std::size_t(a + b2 * s)] == 0.0;
                if (is_diag)
                {
                    F.r = s;
                    continue;
                }
                sym_eig(static_cast<int>(s), D, ev, true);
                const double big = std::max(std::abs(ev.front()), std::abs(ev.back()));
                i64 r = 0;
                for (double l : ev)
                    if (l > o.fr_eig_tol * big)
                        r++;
                F.r = r;
                if (r == s)
                    continue; // positive definite on the component: deletion
                F.V.assign(D.begin(), D.begin() + (s - r) * s); // eigenvectors of the (numerically) zero eigenvalues
                F.Wc.assign(D.begin() + (s - r) * s, D.end());
            }
        }
        if (rejected)
            continue;
        // the fill of the basis changes: per row with entries on a basis component, the new entries
        for (int k = 0; k < nb; k++)
        {
            std::vector<FaceComponent> &cs = comps[std::size_t(k)];
            bool any_basis = false;
            for (const FaceComponent &F : cs)
                any_basis = any_basis || !F.deletion();
            if (!any_basis)
                continue;
            const Layout::Block &B = L.blocks[std::size_t(k)];
            std::vector<i64> comp_of_index(static_cast<std::size_t>(B.n), -1);
            for (std::size_t c = 0; c < cs.size(); c++)
                for (i64 p : cs[c].idx)
                    comp_of_index[std::size_t(p)] = static_cast<i64>(c);
            std::vector<std::pair<i64, i64>> links; // (comp, other: index (>= 0) or -1 - comp)
            auto row_fill = [&](const i64 *idx, i64 e, i64 f) {
                links.clear();
                for (i64 q = e; q < f; q++)
                {
                    i64 i = 0, jj = 0;
                    svec_ij(idx[q] - B.offset, i, jj);
                    const i64 ci_ = comp_of_index[std::size_t(i)], cj = comp_of_index[std::size_t(jj)];
                    const bool bi = ci_ >= 0 && !cs[std::size_t(ci_)].deletion(), bj = cj >= 0 && !cs[std::size_t(cj)].deletion();
                    if ((ci_ >= 0 && cs[std::size_t(ci_)].deletion()) || (cj >= 0 && cs[std::size_t(cj)].deletion()))
                        continue;
                    if (!bi && !bj)
                        continue;
                    // the old entry is replaced by the new ones: attribute -1 to its component(s)
                    if (bi && bj)
                    {
                        cs[std::size_t(ci_)].extra -= 0.5;
                        cs[std::size_t(cj)].extra -= 0.5;
                        links.emplace_back(std::min(ci_, cj), -1 - std::max(ci_, cj));
                    }
                    else if (bi)
                    {
                        cs[std::size_t(ci_)].extra -= 1.0;
                        links.emplace_back(ci_, jj);
                    }
                    else
                    {
                        cs[std::size_t(cj)].extra -= 1.0;
                        links.emplace_back(cj, i);
                    }
                }
                std::sort(links.begin(), links.end());
                links.erase(std::unique(links.begin(), links.end()), links.end());
                for (const std::pair<i64, i64> &l : links)
                {
                    const FaceComponent &F = cs[std::size_t(l.first)];
                    const double d = static_cast<double>(F.idx.size()) - static_cast<double>(F.r);
                    if (l.second >= 0)
                        cs[std::size_t(l.first)].extra += d;
                    else
                    {
                        const i64 c2 = -1 - l.second;
                        const double d2 = static_cast<double>(cs[std::size_t(c2)].idx.size()) - static_cast<double>(cs[std::size_t(c2)].r);
                        if (c2 == l.first)
                            cs[std::size_t(l.first)].extra += d * (d + 1.0) / 2.0;
                        else
                        {
                            cs[std::size_t(l.first)].extra += 0.5 * d * d2;
                            cs[std::size_t(c2)].extra += 0.5 * d * d2;
                        }
                    }
                }
            };
            for (i64 j = 0; j < m; j++)
            {
                const i64 s0 = w.ap[j], e0 = w.ap[j + 1];
                if (s0 == e0)
                    continue;
                // the group of block k in this row (binary search: the entries are sorted)
                const i64 *lo = std::lower_bound(w.ai + s0, w.ai + e0, B.offset);
                const i64 *hi = std::lower_bound(lo, w.ai + e0, B.offset + B.len());
                if (lo != hi)
                    row_fill(w.ai, lo - w.ai, hi - w.ai);
            }
            {
                const i64 *lo = std::lower_bound(static_cast<const i64 *>(w.ci.data()), static_cast<const i64 *>(w.ci.data() + w.ci.size()), B.offset);
                const i64 *hi = std::lower_bound(lo, static_cast<const i64 *>(w.ci.data() + w.ci.size()), B.offset + B.len());
                if (lo != hi)
                    row_fill(w.ci.data(), lo - w.ci.data(), hi - w.ci.data());
            }
            for (std::size_t c = 0; c < cs.size(); c++)
                if (!cs[c].deletion())
                    basis_list.push_back({cs[c].extra / std::max<double>(1.0, double(cs[c].r)), {k, c}});
        }
        // accept the cheapest basis changes within the budget
        std::sort(basis_list.begin(), basis_list.end());
        double total = 0.0;
        for (const auto &bl : basis_list)
        {
            FaceComponent &F = comps[std::size_t(bl.second.first)][bl.second.second];
            if (total + std::max(0.0, F.extra) <= allowed_extra)
                total += std::max(0.0, F.extra);
            else
            {
                for (i64 cc : F.cands)
                    active[std::size_t(cc)] = 0;
                rejected = true;
                rejected_fill++;
            }
        }
        if (!rejected)
            break;
    }
    rep.fr_rejected_fill += rejected_fill;
    std::size_t n_active = 0;
    for (char a : active)
        n_active += a ? 1 : 0;
    if (n_active == 0)
    {
        if (rejected_fill > 0 && o.verbosity >= 1)
            rep.lines.push_back("facial reduction: " + std::to_string(rejected_fill) + " face(s) not substituted: their basis would fill A beyond presolve.fr_max_fill");
        return 0;
    }

    // 3. the new layout and the maps
    Level lvl;
    lvl.what = "faces";
    std::vector<BlockMap> maps(static_cast<std::size_t>(nb));
    Layout Lnew;
    std::vector<LiftPart> parts;
    i64 dims = 0, lp_vars = 0;
    int basis_faces = 0;
    std::vector<int> face_block_of(static_cast<std::size_t>(nb), -1); // index into lvl.faces
    for (int k = 0; k < nb; k++)
    {
        const Layout::Block &B = L.blocks[std::size_t(k)];
        BlockMap &M = maps[std::size_t(k)];
        if (B.kind == ConeKind::Nonnegative && !fixed_vars[std::size_t(k)].empty())
        {
            const std::vector<i64> &fv = fixed_vars[std::size_t(k)];
            lp_vars += static_cast<i64>(fv.size());
            M.kind = BlockMap::Kind::Vector;
            M.tblock.assign(std::size_t(B.n), -1);
            M.tlocal.assign(std::size_t(B.n), -1);
            std::vector<char> fixed(static_cast<std::size_t>(B.n), 0);
            for (i64 v : fv)
                fixed[std::size_t(v)] = 1;
            LiftPart part;
            part.kind = LiftPart::Kind::Select;
            part.dst_block = k;
            const int nbi = static_cast<int>(Lnew.blocks.size());
            for (i64 v = 0; v < B.n; v++)
                if (!fixed[std::size_t(v)])
                {
                    M.tblock[std::size_t(v)] = nbi;
                    M.tlocal[std::size_t(v)] = static_cast<i64>(part.idx.size());
                    part.idx.push_back(v);
                }
            if (!part.idx.empty())
            {
                Layout::Block nbk;
                nbk.kind = ConeKind::Nonnegative;
                nbk.n = static_cast<i64>(part.idx.size());
                Lnew.blocks.push_back(nbk);
                part.src_block = nbi;
                parts.push_back(part);
            }
            FaceLp fl;
            fl.block = k;
            fl.vars = fv;
            lvl.face_lp.push_back(fl);
            continue;
        }
        if (B.kind != ConeKind::Psd || comps[std::size_t(k)].empty())
        {
            M.kind = BlockMap::Kind::Keep;
            M.new_block = static_cast<int>(Lnew.blocks.size());
            Lnew.blocks.push_back(B);
            LiftPart part;
            part.kind = LiftPart::Kind::Identity;
            part.dst_block = k;
            part.src_block = M.new_block;
            parts.push_back(part);
            continue;
        }
        const std::vector<FaceComponent> &cs = comps[std::size_t(k)];
        std::vector<i64> comp_of_index(static_cast<std::size_t>(B.n), -1);
        bool any_basis = false;
        i64 removed_dims = 0;
        for (std::size_t c = 0; c < cs.size(); c++)
        {
            for (i64 p : cs[c].idx)
                comp_of_index[std::size_t(p)] = static_cast<i64>(c);
            any_basis = any_basis || !cs[c].deletion();
            removed_dims += cs[c].r;
            basis_faces += cs[c].deletion() ? 0 : 1;
        }
        dims += removed_dims;
        const i64 n_new = B.n - removed_dims;
        FaceBlock fb;
        fb.block = k;
        fb.n = B.n;
        fb.r = removed_dims;
        fb.n_face = n_new;
        // W: unit columns of the deleted indices, the range eigenvectors of the basis components
        fb.wp.push_back(0);
        for (std::size_t c = 0; c < cs.size(); c++)
        {
            const FaceComponent &F = cs[c];
            const i64 s = static_cast<i64>(F.idx.size());
            if (F.deletion())
                for (i64 p : F.idx)
                {
                    fb.wi.push_back(p);
                    fb.wv.push_back(1.0);
                    fb.wp.push_back(static_cast<i64>(fb.wi.size()));
                }
            else
                for (i64 t = 0; t < F.r; t++)
                {
                    for (i64 a = 0; a < s; a++)
                    {
                        const double v = F.Wc[std::size_t(a + t * s)];
                        if (v != 0.0)
                        {
                            fb.wi.push_back(F.idx[std::size_t(a)]);
                            fb.wv.push_back(v);
                        }
                    }
                    fb.wp.push_back(static_cast<i64>(fb.wi.size()));
                }
        }
        if (n_new == 0)
        {
            M.kind = BlockMap::Kind::Drop;
            fb.part = -1;
        }
        else
        {
            const int nbi = static_cast<int>(Lnew.blocks.size());
            Layout::Block nbk;
            nbk.kind = ConeKind::Psd;
            nbk.n = n_new;
            Lnew.blocks.push_back(nbk);
            LiftPart part;
            part.dst_block = k;
            part.src_block = nbi;
            if (!any_basis)
            {
                M.kind = BlockMap::Kind::Psd;
                M.tblock.assign(std::size_t(B.n), -1);
                M.tlocal.assign(std::size_t(B.n), -1);
                part.kind = LiftPart::Kind::Select;
                for (i64 p = 0; p < B.n; p++)
                    if (comp_of_index[std::size_t(p)] < 0)
                    {
                        M.tblock[std::size_t(p)] = nbi;
                        M.tlocal[std::size_t(p)] = static_cast<i64>(part.idx.size());
                        part.idx.push_back(p);
                    }
            }
            else
            {
                M.kind = BlockMap::Kind::Basis;
                M.new_block = nbi;
                part.kind = LiftPart::Kind::Basis;
                // new indices: untouched indices in order; a basis component's columns where its smallest index is
                std::vector<i64> col0(cs.size(), -1);
                i64 next = 0;
                std::vector<i64> newidx(static_cast<std::size_t>(B.n), -1);
                for (i64 p = 0; p < B.n; p++)
                {
                    const i64 c = comp_of_index[std::size_t(p)];
                    if (c < 0)
                        newidx[std::size_t(p)] = next++;
                    else if (!cs[std::size_t(c)].deletion() && cs[std::size_t(c)].idx.front() == p)
                    {
                        col0[std::size_t(c)] = next;
                        next += static_cast<i64>(cs[std::size_t(c)].idx.size()) - cs[std::size_t(c)].r;
                    }
                }
                // rows of T by old index
                M.trp.assign(std::size_t(B.n) + 1, 0);
                M.unit.assign(std::size_t(B.n), 0);
                for (i64 p = 0; p < B.n; p++)
                {
                    const i64 c = comp_of_index[std::size_t(p)];
                    if (c < 0)
                    {
                        M.trc.push_back(newidx[std::size_t(p)]);
                        M.trv.push_back(1.0);
                        M.unit[std::size_t(p)] = 1;
                    }
                    else if (!cs[std::size_t(c)].deletion())
                    {
                        const FaceComponent &F = cs[std::size_t(c)];
                        const i64 s = static_cast<i64>(F.idx.size()), d = s - F.r;
                        const i64 a = static_cast<i64>(std::lower_bound(F.idx.begin(), F.idx.end(), p) - F.idx.begin());
                        for (i64 t = 0; t < d; t++)
                        {
                            const double v = F.V[std::size_t(a + t * s)];
                            if (v != 0.0)
                            {
                                M.trc.push_back(col0[std::size_t(c)] + t);
                                M.trv.push_back(v);
                            }
                        }
                    }
                    M.trp[std::size_t(p) + 1] = static_cast<i64>(M.trc.size());
                }
                // the columns of T for the lift
                std::vector<std::vector<std::pair<i64, double>>> cols(static_cast<std::size_t>(n_new));
                for (i64 p = 0; p < B.n; p++)
                    for (i64 e = M.trp[std::size_t(p)]; e < M.trp[std::size_t(p) + 1]; e++)
                        cols[std::size_t(M.trc[std::size_t(e)])].emplace_back(p, M.trv[std::size_t(e)]);
                part.tp.push_back(0);
                for (i64 a = 0; a < n_new; a++)
                {
                    for (const std::pair<i64, double> &t : cols[std::size_t(a)])
                    {
                        part.ti.push_back(t.first);
                        part.tv.push_back(t.second);
                    }
                    part.tp.push_back(static_cast<i64>(part.ti.size()));
                }
            }
            fb.part = static_cast<int>(parts.size());
            parts.push_back(part);
        }
        face_block_of[std::size_t(k)] = static_cast<int>(lvl.faces.size());
        lvl.faces.push_back(std::move(fb));
    }
    Lnew.finish();

    // 4. the data of level l that the dual recovery needs: C and every row on the face blocks, the rows and costs of
    // the fixed variables
    std::vector<std::vector<std::pair<i64, std::vector<SymEntry>>>> saved(lvl.faces.size());
    for (FaceBlock &fb : lvl.faces)
    {
        const Layout::Block &B = L.blocks[std::size_t(fb.block)];
        const i64 *lo = std::lower_bound(static_cast<const i64 *>(w.ci.data()), static_cast<const i64 *>(w.ci.data() + w.ci.size()), B.offset);
        const i64 *hi = std::lower_bound(lo, static_cast<const i64 *>(w.ci.data() + w.ci.size()), B.offset + B.len());
        block_entries(B, w.ci.data(), w.cx.data(), lo - w.ci.data(), hi - w.ci.data(), ents);
        for (const SymEntry &e : ents)
        {
            fb.cp.push_back(e.p);
            fb.cq.push_back(e.q);
            fb.cv.push_back(e.v);
        }
        fb.rp.push_back(0);
    }
    std::vector<int> lp_of_block(static_cast<std::size_t>(nb), -1);
    for (std::size_t t = 0; t < lvl.face_lp.size(); t++)
    {
        FaceLp &fl = lvl.face_lp[t];
        lp_of_block[std::size_t(fl.block)] = static_cast<int>(t);
        const Layout::Block &B = L.blocks[std::size_t(fl.block)];
        for (i64 v : fl.vars)
        {
            const i64 g = B.offset + v;
            const i64 *it = std::lower_bound(static_cast<const i64 *>(w.ci.data()), static_cast<const i64 *>(w.ci.data() + w.ci.size()), g);
            fl.c.push_back(it != w.ci.data() + w.ci.size() && *it == g ? w.cx[std::size_t(it - w.ci.data())] : 0.0);
        }
    }
    std::vector<std::vector<std::vector<std::pair<i64, double>>>> lp_rows(lvl.face_lp.size());
    for (std::size_t t = 0; t < lvl.face_lp.size(); t++)
        lp_rows[t].resize(lvl.face_lp[t].vars.size());
    for (i64 j = 0; j < m; j++)
    {
        i64 e = w.ap[j];
        const i64 end = w.ap[j + 1];
        while (e < end)
        {
            int k = 0;
            const i64 f = group_end(L, w.ai, e, end, k);
            const Layout::Block &B = L.blocks[std::size_t(k)];
            if (face_block_of[std::size_t(k)] >= 0)
            {
                FaceBlock &fb = lvl.faces[std::size_t(face_block_of[std::size_t(k)])];
                block_entries(B, w.ai, w.ax, e, f, ents);
                fb.rows.push_back(j);
                for (const SymEntry &s : ents)
                {
                    fb.rpp.push_back(s.p);
                    fb.rqq.push_back(s.q);
                    fb.rv.push_back(s.v);
                }
                fb.rp.push_back(static_cast<i64>(fb.rv.size()));
            }
            else if (lp_of_block[std::size_t(k)] >= 0)
            {
                const FaceLp &fl = lvl.face_lp[std::size_t(lp_of_block[std::size_t(k)])];
                for (i64 q = e; q < f; q++)
                {
                    const i64 v = w.ai[q] - B.offset;
                    auto it = std::lower_bound(fl.vars.begin(), fl.vars.end(), v);
                    if (it != fl.vars.end() && *it == v)
                        lp_rows[std::size_t(lp_of_block[std::size_t(k)])][std::size_t(it - fl.vars.begin())].emplace_back(j, w.ax[q]);
                }
            }
            e = f;
        }
    }
    for (std::size_t t = 0; t < lvl.face_lp.size(); t++)
    {
        FaceLp &fl = lvl.face_lp[t];
        fl.vp.push_back(0);
        for (const std::vector<std::pair<i64, double>> &col : lp_rows[t])
        {
            for (const std::pair<i64, double> &e : col)
            {
                fl.vrow.push_back(e.first);
                fl.vval.push_back(e.second);
            }
            fl.vp.push_back(static_cast<i64>(fl.vrow.size()));
        }
    }

    // 5. apply: the certificates are removed, rows emptied by the face too (b = 0) or the problem is infeasible
    std::vector<char> removed(static_cast<std::size_t>(m), 0);
    for (std::size_t c = 0; c < cand.size(); c++)
        if (active[c])
        {
            removed[std::size_t(cand[c])] = 1;
            lvl.face_rows.push_back(cand[c]);
            lvl.face_coef.push_back(-cand_sign[c] * cand_scale[c]);
        }
    i64 emptied = 0, infeasible_row = -1;
    const i64 nnz_before = w.nnz();
    if (!apply(w, maps, Lnew, removed, lvl, false, &emptied, &infeasible_row))
    {
        rep.infeasible = true;
        rep.infeasible_reason = "a constraint with b = " + fmt(w.b[std::size_t(infeasible_row)]) +
                                " has no entries left on the face that the facial certificates prove: the problem is infeasible";
        return -1;
    }
    lvl.parts = std::move(parts);
    ps.levels.push_back(std::move(lvl));
    rep.fr_rows += static_cast<i64>(n_active);
    rep.fr_emptied_rows += emptied;
    rep.fr_psd_dims += dims;
    rep.fr_lp_vars += lp_vars;
    rep.fr_depth++;
    rep.fr_basis_faces += basis_faces;
    std::ostringstream line;
    line << "facial reduction (depth " << rep.fr_depth << "): " << n_active << " constraint(s) <A_i, X> = 0 with A_i semidefinite removed, " << dims
         << " PSD dimension(s) and " << lp_vars << " nonnegative variable(s) removed";
    if (basis_faces)
        line << " (" << basis_faces << " face(s) by an orthonormal basis)";
    if (emptied)
        line << "; " << emptied << " constraint(s) with b = 0 emptied by the face removed";
    line << "; nnz(A) " << nnz_before << " -> " << w.nnz();
    if (rejected_fill)
        line << "; " << rejected_fill << " face(s) not substituted (fill)";
    rep.lines.push_back(line.str());
    return 1;
}

ProblemData to_problem(const Work &w, const ProblemData &original)
{
    ProblemData P;
    P.At.rows = w.layout.vec_len;
    P.At.cols = w.m;
    P.At.colptr.assign(w.ap, w.ap + w.m + 1);
    P.At.rowind.assign(w.ai, w.ai + w.nnz());
    P.At.val.assign(w.ax, w.ax + w.nnz());
    P.b.size = w.m;
    for (i64 j = 0; j < w.m; j++)
        if (w.b[std::size_t(j)] != 0.0)
        {
            P.b.index.push_back(j);
            P.b.val.push_back(w.b[std::size_t(j)]);
        }
    P.C.size = w.layout.vec_len;
    for (std::size_t q = 0; q < w.ci.size(); q++)
        if (w.cx[q] != 0.0)
        {
            P.C.index.push_back(w.ci[q]);
            P.C.val.push_back(w.cx[q]);
        }
    for (const Layout::Block &B : w.layout.blocks)
    {
        ConeSpec c;
        c.kind = B.kind;
        c.size = B.n;
        P.cones.push_back(c);
    }
    P.sense = original.sense;
    P.objective_offset = original.objective_offset;
    P.source.format = original.source.format;
    P.source.path = original.source.path;
    P.source.report.push_back("presolved");
    return P;
}

} // namespace

std::string Report::summary() const
{
    std::ostringstream s;
    if (infeasible)
    {
        s << "presolve: " << infeasible_reason << "; the problem is solved as read";
        return s.str();
    }
    if (!changed)
    {
        s << "presolve: no reduction applies (" << m_in << " constraints, " << blocks_in << " blocks; " << seconds << " s)";
        return s.str();
    }
    s << "presolve: " << m_in << " -> " << m_out << " constraints, vec_len " << vec_len_in << " -> " << vec_len_out << ", nnz(A) " << nnz_in << " -> "
      << nnz_out << ", " << blocks_in << " -> " << blocks_out << " blocks (largest PSD " << largest_block_in << " -> " << largest_block_out
      << ", sum n^3 " << fmt(eig_cost_in) << " -> " << fmt(eig_cost_out) << "); " << seconds << " s";
    return s.str();
}

std::string Report::json() const
{
    std::ostringstream s;
    s.precision(17);
    s << "{\"changed\": " << (changed ? "true" : "false") << ", \"infeasible\": " << (infeasible ? "true" : "false") << ", \"m_in\": " << m_in
      << ", \"m_out\": " << m_out << ", \"vec_len_in\": " << vec_len_in << ", \"vec_len_out\": " << vec_len_out << ", \"nnz_in\": " << nnz_in
      << ", \"nnz_out\": " << nnz_out << ", \"blocks_in\": " << blocks_in << ", \"blocks_out\": " << blocks_out << ", \"largest_block_in\": "
      << largest_block_in << ", \"largest_block_out\": " << largest_block_out << ", \"eig_cost_in\": " << eig_cost_in << ", \"eig_cost_out\": "
      << eig_cost_out << ", \"empty_rows\": " << empty_rows << ", \"duplicate_rows\": " << duplicate_rows << ", \"dependent_rows\": "
      << dependent_rows << ", \"dependent_core_rows\": " << dependent_core_rows << ", \"fr_rows\": " << fr_rows << ", \"fr_emptied_rows\": "
      << fr_emptied_rows << ", \"fr_psd_dims\": " << fr_psd_dims << ", \"fr_lp_vars\": " << fr_lp_vars << ", \"fr_depth\": " << fr_depth
      << ", \"fr_basis_faces\": " << fr_basis_faces << ", \"fr_rejected_fill\": " << fr_rejected_fill << ", \"fr_rejected_support\": "
      << fr_rejected_support << ", \"split_blocks\": " << split_blocks << ", \"unused_indices\": " << unused_indices << ", \"lp_from_psd\": "
      << lp_from_psd << ", \"fixed_variables\": " << fixed_variables << ", \"cross_rows\": " << cross_rows << ", \"duplicate_consistency\": " << duplicate_consistency
      << ", \"dependent_span_residual\": " << dependent_span_residual << ", \"dependent_consistency\": " << dependent_consistency
      << ", \"passes\": " << passes << ", \"seconds\": " << seconds << "}";
    return s.str();
}

Result run(const ProblemData &problem, const Options &o)
{
    problem.validate();
    const auto t0 = std::chrono::steady_clock::now();
    Result res;
    Report &rep = res.report;
    Work w;
    w.layout = Layout::of(problem.cones);
    w.m = problem.num_constraints();
    w.ap = problem.At.colptr.data();
    w.ai = problem.At.rowind.data();
    w.ax = problem.At.val.data();
    w.b.assign(std::size_t(w.m), 0.0);
    for (std::size_t q = 0; q < problem.b.index.size(); q++)
        w.b[std::size_t(problem.b.index[q])] += problem.b.val[q];
    {
        std::vector<std::pair<i64, double>> c;
        for (std::size_t q = 0; q < problem.C.index.size(); q++)
            c.emplace_back(problem.C.index[q], problem.C.val[q]);
        sort_merge(c);
        for (const std::pair<i64, double> &e : c)
            if (e.second != 0.0)
            {
                w.ci.push_back(e.first);
                w.cx.push_back(e.second);
            }
    }
    rep.m_in = w.m;
    rep.vec_len_in = w.layout.vec_len;
    rep.nnz_in = w.nnz();
    rep.blocks_in = static_cast<int>(w.layout.blocks.size());
    rep.largest_block_in = largest_block(w.layout);
    rep.eig_cost_in = eig_cost(w.layout);
    auto unchanged = [&]() {
        rep.changed = false;
        rep.m_out = rep.m_in;
        rep.vec_len_out = rep.vec_len_in;
        rep.nnz_out = rep.nnz_in;
        rep.blocks_out = rep.blocks_in;
        rep.largest_block_out = rep.largest_block_in;
        rep.eig_cost_out = rep.eig_cost_in;
        rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    };
    for (ConeSpec c : problem.cones)
        if (c.kind != ConeKind::Free && c.kind != ConeKind::Nonnegative && c.kind != ConeKind::Psd)
        {
            rep.lines.push_back("presolve: cones other than free, nonnegative and PSD: not applied");
            return unchanged();
        }
    for (const Layout::Block &B : w.layout.blocks)
        if (B.n == 0)
        {
            rep.lines.push_back("presolve: an empty cone: not applied");
            return unchanged();
        }
    Postsolve ps;
    try
    {
        for (int pass = 0; pass < o.max_passes; pass++)
        {
            int changed = 0, r = 0;
            if (o.empty_rows)
            {
                if ((r = reduce_empty(w, ps, rep)) < 0)
                    break;
                changed += r;
            }
            if (o.facial_reduction && !w.layout.blocks.empty())
            {
                if ((r = reduce_faces(w, ps, rep, o)) < 0)
                    break;
                changed += r;
            }
            if (o.split_blocks && !w.layout.blocks.empty())
            {
                r = reduce_structure(w, ps, rep, o.sign_symmetry);
                changed += r;
            }
            if (o.duplicate_rows)
            {
                if ((r = reduce_duplicates(w, ps, rep, o)) < 0)
                    break;
                changed += r;
            }
            rep.passes = pass + 1;
            if (changed == 0)
                break;
        }
        if (!rep.infeasible && o.dependent_rows)
            reduce_dependent(w, ps, rep, o);
    }
    catch (const std::exception &e)
    {
        rep.lines.push_back(std::string("presolve failed (") + e.what() + "): the problem is solved as read");
        return unchanged();
    }
    if (rep.infeasible)
    {
        rep.lines.push_back("presolve: " + rep.infeasible_reason + "; the problem is solved as read");
        return unchanged();
    }
    if (ps.levels.empty())
        return unchanged();
    if (w.layout.blocks.empty() || w.layout.vec_len == 0)
    {
        rep.lines.push_back("presolve: every variable was removed (the reduced problem is empty): the problem is solved as read");
        return unchanged();
    }
    res.reduced = to_problem(w, problem);
    ps.vec_len_original = rep.vec_len_in;
    ps.m_original = rep.m_in;
    ps.vec_len_reduced = w.layout.vec_len;
    ps.m_reduced = w.m;
    ps.dual_delta = o.dual_delta;
    {
        std::vector<double> c(static_cast<std::size_t>(problem.vec_len()), 0.0); // (a reader may leave repeated indices)
        for (std::size_t q = 0; q < problem.C.val.size(); q++)
            c[std::size_t(problem.C.index[q])] += problem.C.val[q];
        double c2 = 0.0;
        for (double v : c)
            c2 += v * v;
        ps.c_norm = std::sqrt(c2);
    }
    for (std::size_t q = 0; q < problem.C.val.size(); q++)
        ps.c_max_abs = std::max(ps.c_max_abs, std::abs(problem.C.val[q]));
    for (const Level &lv : ps.levels)
        if (!lv.face_rows.empty() || !lv.faces.empty() || !lv.face_lp.empty())
            ps.face_levels++;
    rep.changed = true;
    rep.m_out = w.m;
    rep.vec_len_out = w.layout.vec_len;
    rep.nnz_out = w.nnz();
    rep.blocks_out = static_cast<int>(w.layout.blocks.size());
    rep.largest_block_out = largest_block(w.layout);
    rep.eig_cost_out = eig_cost(w.layout);
    res.postsolve = std::make_shared<Postsolve>(std::move(ps));
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace presolve
} // namespace cuadmm
