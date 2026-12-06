/*

    presolve/postsolve.cc

    Postsolve::lift: the levels in reverse order. A rows-only level expands y (zeros on the removed rows). A level
    that changes the vector lifts X and S block by block (X_l = T X_{l+1} T'; the same map for S, then C on the
    entries no part covers, where A has no entries). A level with facial rows recovers their multipliers as cuSKY's
    postsolve does: in the coordinates [T W] of a face block (T the face, W its orthonormal complement),

        Z(t) = C - A'y(t) = [[Z_ff, G], [G', H + t A_w]],   A_w = W' M W > 0,  M = sum_r s_r A_r / ||a_r||,

    and with S_f the dual slack of the next level on the face, S = Z(t) + T (S_f - Z_ff) T' is [[S_f, G], [G', H + t A_w]].
    It is semidefinite up to delta when t >= lambda_max(A_w^{-1/2} (G' (S_f^+ + delta I)^{-1} G - H) A_w^{-1/2}) (the
    Schur complement); a removed nonnegative variable needs t >= -z_j(0) / m_j. The smallest such t over the level gives
    y_r = -s_r t / ||a_r|| (b_r = 0: the dual objective does not change). The dual residual A'y + S - C of the level is
    then T (S_f - Z_ff) T', that of the next level: the orthonormal maps carry the reduced problem's dual residual to the
    problem as read unchanged.

    The choice of delta (lift_scored). The ADMM's S_f is a projection: it is singular on the range of X, and G is of the
    size of the residuals there, so t ~ |G|^2 / delta; over several levels the multipliers of the inner facial rows
    enter Z_ff, G and H of the outer ones, and t compounds (neu3g, depth 8: t = 3.7e23 with delta = 1e-10). S is formed
    from terms of size t, so its rounding (eps times the largest row sum of the absolute values of the terms, as
    cuSKY's z_round_est) grows with t, while the violation that delta allows shrinks with it: delta starts at a tenth
    of the tolerance over the levels (the violation it allows is below a tenth of the tolerance) and moves towards
    whichever of the two dominates while the sum stays above that.

*/

#include "presolve/presolve.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "presolve/presolve_internal.h"

namespace cuadmm
{
namespace presolve
{

using namespace detail;

namespace
{

/// dense n x n (column-major) of a block given by symmetric entries (p <= q, matrix units)
void add_entries(i64 n, const std::int64_t *pp, const std::int64_t *qq, const double *vv, i64 cnt, double scale, std::vector<double> &M)
{
    for (i64 e = 0; e < cnt; e++)
    {
        const i64 p = pp[e], q = qq[e];
        const double v = scale * vv[e];
        M[std::size_t(p + q * n)] += v;
        if (p != q)
            M[std::size_t(q + p * n)] += v;
    }
}

/// X_dst (block of level l) from X_src (block of level l+1) for one part; the destination entries are assigned
void lift_part(const LiftPart &part, const Layout &before, const Layout &after, const double *src, double *dst)
{
    const Layout::Block &D = before.blocks[std::size_t(part.dst_block)];
    const Layout::Block &S = after.blocks[std::size_t(part.src_block)];
    const double *s = src + S.offset;
    double *d = dst + D.offset;
    switch (part.kind)
    {
    case LiftPart::Kind::Identity:
        std::copy(s, s + S.len(), d);
        break;
    case LiftPart::Kind::Select:
        if (D.kind == ConeKind::Psd)
        {
            i64 k = 0;
            for (i64 b = 0; b < S.n; b++)
                for (i64 a = 0; a <= b; a++, k++)
                    d[svec_index(part.idx[std::size_t(a)], part.idx[std::size_t(b)])] = s[k];
        }
        else
            for (i64 j = 0; j < S.n; j++)
                d[part.idx[std::size_t(j)]] = s[j];
        break;
    case LiftPart::Kind::DiagFromLp:
        for (i64 j = 0; j < S.n; j++)
            d[svec_index(part.idx[std::size_t(j)], part.idx[std::size_t(j)])] = s[j];
        break;
    case LiftPart::Kind::Basis:
    {
        const i64 n = D.n, nf = S.n;
        std::vector<double> Xs, Y(std::size_t(n * nf), 0.0), Xd(std::size_t(n * n), 0.0);
        svec_to_dense(nf, s, Xs);
        // Y = T Xs (n x nf)
        for_each_t(part, nf, [&](i64 a, i64 p, double v) {
            for (i64 b = 0; b < nf; b++)
                Y[std::size_t(p + b * n)] += v * Xs[std::size_t(a + b * nf)];
        });
        // Xd = Y T'
        for_each_t(part, nf, [&](i64 b, i64 q, double v) {
            for (i64 p = 0; p < n; p++)
                Xd[std::size_t(p + q * n)] += v * Y[std::size_t(p + b * n)];
        });
        dense_to_svec(n, Xd, d);
        break;
    }
    }
}

/// X_src (block of level l+1) = T' X_dst T for one part
void restrict_part(const LiftPart &part, const Layout &before, const Layout &after, const double *dst, double *src)
{
    const Layout::Block &D = before.blocks[std::size_t(part.dst_block)];
    const Layout::Block &S = after.blocks[std::size_t(part.src_block)];
    double *s = src + S.offset;
    const double *d = dst + D.offset;
    switch (part.kind)
    {
    case LiftPart::Kind::Identity:
        std::copy(d, d + S.len(), s);
        break;
    case LiftPart::Kind::Select:
        if (D.kind == ConeKind::Psd)
        {
            i64 k = 0;
            for (i64 b = 0; b < S.n; b++)
                for (i64 a = 0; a <= b; a++, k++)
                    s[k] = d[svec_index(part.idx[std::size_t(a)], part.idx[std::size_t(b)])];
        }
        else
            for (i64 j = 0; j < S.n; j++)
                s[j] = d[part.idx[std::size_t(j)]];
        break;
    case LiftPart::Kind::DiagFromLp:
        for (i64 j = 0; j < S.n; j++)
            s[j] = d[svec_index(part.idx[std::size_t(j)], part.idx[std::size_t(j)])];
        break;
    case LiftPart::Kind::Basis:
    {
        const i64 n = D.n, nf = S.n;
        std::vector<double> Xd, Y(std::size_t(nf * n), 0.0), Xs(std::size_t(nf * nf), 0.0);
        svec_to_dense(n, d, Xd);
        // Y = T' Xd (nf x n)
        for_each_t(part, nf, [&](i64 a, i64 p, double v) {
            for (i64 q = 0; q < n; q++)
                Y[std::size_t(a + q * nf)] += v * Xd[std::size_t(p + q * n)];
        });
        // Xs = Y T
        for_each_t(part, nf, [&](i64 b, i64 q, double v) {
            for (i64 a = 0; a < nf; a++)
                Xs[std::size_t(a + b * nf)] += v * Y[std::size_t(a + q * nf)];
        });
        dense_to_svec(nf, Xs, s);
        break;
    }
    }
}

/// C = A' B (A: n x p, B: n x q, column-major)
std::vector<double> at_b(const std::vector<double> &A, const std::vector<double> &B, i64 n, i64 p, i64 q)
{
    std::vector<double> C(static_cast<std::size_t>(p * q), 0.0);
    for (i64 j = 0; j < q; j++)
        for (i64 i = 0; i < p; i++)
        {
            double s = 0.0;
            const double *a = A.data() + i * n, *b = B.data() + j * n;
            for (i64 k = 0; k < n; k++)
                s += a[k] * b[k];
            C[std::size_t(i + j * p)] = s;
        }
    return C;
}

/// C = A B (A: n x k, B: k x q)
std::vector<double> a_b(const std::vector<double> &A, const std::vector<double> &B, i64 n, i64 k, i64 q)
{
    std::vector<double> C(static_cast<std::size_t>(n * q), 0.0);
    for (i64 j = 0; j < q; j++)
        for (i64 t = 0; t < k; t++)
        {
            const double b = B[std::size_t(t + j * k)];
            if (b == 0.0)
                continue;
            const double *a = A.data() + t * n;
            double *c = C.data() + j * n;
            for (i64 i = 0; i < n; i++)
                c[i] += a[i] * b;
        }
    return C;
}

void recover_faces(const Level &lv, const std::vector<double> &S_next, std::vector<double> &yl, std::vector<double> &Sl, double delta,
                   LiftInfo *info)
{
    constexpr double kEps = 2.220446049250313e-16;
    std::unordered_map<i64, double> coef;
    for (std::size_t i = 0; i < lv.face_rows.size(); i++)
        coef[lv.face_rows[i]] = lv.face_coef[i];
    double t = 0.0;
    struct Pre
    {
        std::vector<double> Z0, M, Sf;
        std::vector<double> rs0, rsm; // row sums of |terms| of Z0 (C, the multipliers of the kept rows, the face's S) and of M
        const LiftPart *part = nullptr;
        i64 n = 0, nf = 0;
    };
    std::vector<Pre> pre(lv.faces.size());
    for (std::size_t f = 0; f < lv.faces.size(); f++)
    {
        const FaceBlock &fb = lv.faces[f];
        Pre &P = pre[f];
        const i64 n = fb.n;
        P.n = n;
        P.nf = fb.n_face;
        P.Z0.assign(std::size_t(n * n), 0.0);
        P.M.assign(std::size_t(n * n), 0.0);
        P.rs0.assign(std::size_t(n), 0.0);
        P.rsm.assign(std::size_t(n), 0.0);
        auto abs_rows = [&](const std::int64_t *pp, const std::int64_t *qq, const double *vv, i64 cnt, double scale, std::vector<double> &rs) {
            for (i64 e = 0; e < cnt; e++)
            {
                const double a = std::abs(scale * vv[e]);
                rs[std::size_t(pp[e])] += a;
                if (pp[e] != qq[e])
                    rs[std::size_t(qq[e])] += a;
            }
        };
        add_entries(n, fb.cp.data(), fb.cq.data(), fb.cv.data(), static_cast<i64>(fb.cv.size()), 1.0, P.Z0);
        abs_rows(fb.cp.data(), fb.cq.data(), fb.cv.data(), static_cast<i64>(fb.cv.size()), 1.0, P.rs0);
        for (std::size_t r = 0; r < fb.rows.size(); r++)
        {
            const i64 j = fb.rows[r];
            const i64 s = fb.rp[r], e = fb.rp[r + 1];
            const double yj = yl[std::size_t(j)]; // 0 for the facial rows (set below) and the emptied rows
            if (yj != 0.0)
            {
                add_entries(n, fb.rpp.data() + s, fb.rqq.data() + s, fb.rv.data() + s, e - s, -yj, P.Z0);
                abs_rows(fb.rpp.data() + s, fb.rqq.data() + s, fb.rv.data() + s, e - s, yj, P.rs0);
            }
            auto it = coef.find(j);
            if (it != coef.end())
            {
                add_entries(n, fb.rpp.data() + s, fb.rqq.data() + s, fb.rv.data() + s, e - s, -it->second, P.M);
                abs_rows(fb.rpp.data() + s, fb.rqq.data() + s, fb.rv.data() + s, e - s, it->second, P.rsm);
            }
        }
        // W (n x r) dense
        const i64 r = fb.r;
        std::vector<double> W(static_cast<std::size_t>(n * r), 0.0);
        for (i64 c = 0; c < r; c++)
            for (i64 e = fb.wp[std::size_t(c)]; e < fb.wp[std::size_t(c) + 1]; e++)
                W[std::size_t(fb.wi[std::size_t(e)] + c * n)] = fb.wv[std::size_t(e)];
        std::vector<double> ZW = a_b(P.Z0, W, n, n, r), MW = a_b(P.M, W, n, n, r);
        std::vector<double> H = at_b(W, ZW, n, r, r), Aw = at_b(W, MW, n, r, r);
        std::vector<double> K(static_cast<std::size_t>(r * r), 0.0);
        if (P.nf > 0)
        {
            const LiftPart &part = lv.parts[std::size_t(fb.part)];
            P.part = &part;
            const Layout::Block &SB = lv.after.blocks[std::size_t(part.src_block)];
            svec_to_dense(P.nf, S_next.data() + SB.offset, P.Sf);
            // the face's S enters S as T (S_f - T' Z0 T) T': its row sums of |terms| through |T|
            std::vector<double> rsf(std::size_t(P.nf), 0.0), colsum(std::size_t(P.nf), 0.0);
            for (i64 b = 0; b < P.nf; b++)
                for (i64 a = 0; a < P.nf; a++)
                    rsf[std::size_t(a)] += std::abs(P.Sf[std::size_t(a + b * P.nf)]);
            double c1 = 0.0;
            for_each_t(part, P.nf, [&](i64 a, i64, double v) { colsum[std::size_t(a)] += std::abs(v); });
            for (double v : colsum)
                c1 = std::max(c1, v);
            for_each_t(part, P.nf, [&](i64 a, i64 p, double v) { P.rs0[std::size_t(p)] += std::abs(v) * rsf[std::size_t(a)] * c1; });
            std::vector<double> G(static_cast<std::size_t>(P.nf * r), 0.0); // T' Z0 W (nf x r)
            for_each_t(part, P.nf, [&](i64 a, i64 p, double v) {
                for (i64 c = 0; c < r; c++)
                    G[std::size_t(a + c * P.nf)] += v * ZW[std::size_t(p + c * n)];
            });
            std::vector<double> Q = P.Sf, lam;
            sym_eig(static_cast<int>(P.nf), Q, lam, true);
            std::vector<double> QG = at_b(Q, G, P.nf, P.nf, r); // nf x r
            for (i64 c = 0; c < r; c++)
                for (i64 i = 0; i < P.nf; i++)
                    QG[std::size_t(i + c * P.nf)] /= std::sqrt(std::max(lam[std::size_t(i)], 0.0) + delta);
            K = at_b(QG, QG, P.nf, r, r);
        }
        for (std::size_t q = 0; q < K.size(); q++)
            K[q] -= H[q];
        if (r > 0)
        {
            std::vector<double> K2 = K, Aw2 = Aw;
            try
            {
                t = std::max(t, gen_eig_max(static_cast<int>(r), K, Aw));
            }
            catch (const std::exception &)
            {
                // A_w numerically singular: t >= lambda_max(K) / lambda_min(A_w), a larger multiplier
                std::vector<double> wk, wa;
                sym_eig(static_cast<int>(r), K2, wk, false);
                sym_eig(static_cast<int>(r), Aw2, wa, false);
                if (wk.back() > 0.0)
                    t = std::max(t, wk.back() / std::max(wa.front(), 1e-300));
            }
        }
    }
    for (const FaceLp &fl : lv.face_lp)
        for (std::size_t v = 0; v < fl.vars.size(); v++)
        {
            double z0 = fl.c[v], mm = 0.0;
            for (i64 e = fl.vp[v]; e < fl.vp[v + 1]; e++)
            {
                const i64 j = fl.vrow[std::size_t(e)];
                z0 -= yl[std::size_t(j)] * fl.vval[std::size_t(e)];
                auto it = coef.find(j);
                if (it != coef.end())
                    mm -= it->second * fl.vval[std::size_t(e)];
            }
            if (mm > 0.0)
                t = std::max(t, -z0 / mm);
        }
    t = std::max(t, 0.0);
    for (std::size_t i = 0; i < lv.face_rows.size(); i++)
        yl[std::size_t(lv.face_rows[i])] = lv.face_coef[i] * t;
    double lam_min = 0.0, rounding = 0.0;
    for (std::size_t f = 0; f < lv.faces.size(); f++)
    {
        const FaceBlock &fb = lv.faces[f];
        Pre &P = pre[f];
        const i64 n = P.n, nf = P.nf;
        for (i64 p = 0; p < n; p++)
            rounding = std::max(rounding, kEps * (P.rs0[std::size_t(p)] + t * P.rsm[std::size_t(p)]));
        std::vector<double> Sblk(static_cast<std::size_t>(n * n));
        for (std::size_t q = 0; q < Sblk.size(); q++)
            Sblk[q] = P.Z0[q] + t * P.M[q];
        if (nf > 0)
        {
            // + T (S_f - T' Z0 T) T', with T by its sparse columns
            const LiftPart &part = *P.part;
            std::vector<double> Y(static_cast<std::size_t>(nf * n), 0.0), R(std::size_t(nf * nf), 0.0);
            for_each_t(part, nf, [&](i64 a, i64 p, double v) { // Y = T' Z0 (nf x n)
                for (i64 q = 0; q < n; q++)
                    Y[std::size_t(a + q * nf)] += v * P.Z0[std::size_t(p + q * n)];
            });
            for_each_t(part, nf, [&](i64 b, i64 q, double v) { // R = Y T
                for (i64 a = 0; a < nf; a++)
                    R[std::size_t(a + b * nf)] += v * Y[std::size_t(a + q * nf)];
            });
            for (std::size_t q = 0; q < R.size(); q++)
                R[q] = P.Sf[q] - R[q];
            std::vector<double> TR(static_cast<std::size_t>(n * nf), 0.0);
            for_each_t(part, nf, [&](i64 a, i64 p, double v) { // TR = T R (n x nf)
                for (i64 b = 0; b < nf; b++)
                    TR[std::size_t(p + b * n)] += v * R[std::size_t(a + b * nf)];
            });
            for_each_t(part, nf, [&](i64 b, i64 q, double v) { // + TR T'
                for (i64 p = 0; p < n; p++)
                    Sblk[std::size_t(p + q * n)] += v * TR[std::size_t(p + b * n)];
            });
        }
        const Layout::Block &B = lv.before.blocks[std::size_t(fb.block)];
        dense_to_svec(n, Sblk, Sl.data() + B.offset);
        if (info && n <= 10000)
        {
            std::vector<double> w;
            sym_eig(static_cast<int>(n), Sblk, w, false);
            lam_min = std::min(lam_min, w.empty() ? 0.0 : w.front());
        }
        else if (info)
            info->unchecked_blocks++;
    }
    for (const FaceLp &fl : lv.face_lp)
    {
        const Layout::Block &B = lv.before.blocks[std::size_t(fl.block)];
        for (std::size_t v = 0; v < fl.vars.size(); v++)
        {
            double z = fl.c[v], za = std::abs(fl.c[v]);
            for (i64 e = fl.vp[v]; e < fl.vp[v + 1]; e++)
            {
                const double term = yl[std::size_t(fl.vrow[std::size_t(e)])] * fl.vval[std::size_t(e)];
                z -= term;
                za += std::abs(term);
            }
            Sl[std::size_t(B.offset + fl.vars[v])] = z;
            lam_min = std::min(lam_min, z);
            rounding = std::max(rounding, kEps * za);
        }
    }
    if (info)
    {
        info->face_levels++;
        info->t_max = std::max(info->t_max, t);
        info->recovery_lambda_min = std::min(info->recovery_lambda_min, lam_min);
        info->rounding = std::max(info->rounding, rounding);
    }
}

} // namespace

Iterate Postsolve::lift(const std::vector<double> &X, const std::vector<double> &y, const std::vector<double> &S, LiftInfo *info,
                        double delta) const
{
    if (static_cast<i64>(X.size()) != vec_len_reduced || static_cast<i64>(S.size()) != vec_len_reduced || static_cast<i64>(y.size()) != m_reduced)
        throw std::invalid_argument("Postsolve::lift: the iterate does not match the reduced problem");
    if (!(delta > 0.0))
        delta = dual_delta > 0.0 ? dual_delta : 1e-10;
    if (info)
        info->delta = face_levels > 0 ? delta : 0.0; // (without faces delta does nothing)
    const double delta_abs = delta * (1.0 + c_max_abs);
    Iterate cur{X, y, S};
    for (std::size_t l = levels.size(); l-- > 0;)
    {
        const Level &lv = levels[l];
        std::vector<double> yl(static_cast<std::size_t>(lv.m_before), 0.0);
        for (std::size_t k = 0; k < lv.kept.size(); k++)
            yl[std::size_t(lv.kept[k])] = cur.y[k];
        if (lv.rows_only)
        {
            cur.y.swap(yl);
            continue;
        }
        std::vector<double> Xl(static_cast<std::size_t>(lv.before.vec_len), 0.0), Sl(std::size_t(lv.before.vec_len), 0.0);
        for (const LiftPart &part : lv.parts)
        {
            lift_part(part, lv.before, lv.after, cur.X.data(), Xl.data());
            lift_part(part, lv.before, lv.after, cur.S.data(), Sl.data());
        }
        for (std::size_t q = 0; q < lv.dropped_c_index.size(); q++)
            Sl[std::size_t(lv.dropped_c_index[q])] += lv.dropped_c_val[q];
        if (!lv.face_rows.empty() || !lv.faces.empty() || !lv.face_lp.empty())
            recover_faces(lv, cur.S, yl, Sl, delta_abs, info);
        cur.X.swap(Xl);
        cur.S.swap(Sl);
        cur.y.swap(yl);
    }
    return cur;
}

double Postsolve::recovery_violation(const LiftInfo &info) const
{
    return (std::max(-info.recovery_lambda_min, 0.0) + info.rounding) / (1.0 + c_norm);
}

Iterate Postsolve::lift_scored(const std::vector<double> &X, const std::vector<double> &y, const std::vector<double> &S, double tol,
                               LiftInfo *info) const
{
    if (face_levels == 0 || dual_delta > 0.0)
    {
        Iterate it = lift(X, y, S, info);
        if (info)
            info->candidates = 1;
        return it;
    }
    // S >= -(delta (1 + max |C_ij|)) I per level, so a tenth of tol over the levels keeps the violation that delta
    // allows below a tenth of tol (1 + max |C_ij| <= 1 + ||C||); the multipliers t grow as delta shrinks (the reduced
    // S is singular on the range of X: t ~ |G|^2 / delta, compounded over the levels), and with them the rounding of S
    tol = std::min(std::max(tol, 1e-14), 1e-1);
    const double target = 0.1 * tol;
    Iterate best;
    LiftInfo best_info;
    double best_v = 0.0, d = 0.1 * tol / face_levels;
    int tried = 0, dir = 0; // +1: larger deltas (rounding dominates: t is large), -1: smaller ones (delta's own violation)
    for (int k = 0; k < 4; k++)
    {
        LiftInfo inf;
        Iterate it = lift(X, y, S, &inf, d);
        tried++;
        const double v = recovery_violation(inf);
        const bool better = k == 0 || v < best_v || (!std::isfinite(best_v) && std::isfinite(v));
        if (better)
        {
            best = std::move(it);
            best_info = inf;
            best_v = v;
        }
        if (best_v <= target)
            break;
        if (k == 0)
            dir = !std::isfinite(v) || inf.rounding / (1.0 + c_norm) > 0.5 * v ? +1 : -1;
        else if (!(v <= 10.0 * best_v))
            break; // past the balance of the two
        d *= dir > 0 ? 100.0 : 1e-2;
        if (d > 1e-2)
            break;
    }
    if (info)
    {
        *info = best_info;
        info->candidates = tried;
    }
    return best;
}

Iterate Postsolve::restrict(const Iterate &in) const
{
    if (static_cast<i64>(in.X.size()) != vec_len_original || static_cast<i64>(in.S.size()) != vec_len_original || static_cast<i64>(in.y.size()) != m_original)
        throw std::invalid_argument("Postsolve::restrict: the iterate does not match the problem as read");
    Iterate cur = in;
    for (const Level &lv : levels)
    {
        std::vector<double> yn(lv.kept.size());
        for (std::size_t k = 0; k < lv.kept.size(); k++)
            yn[k] = cur.y[std::size_t(lv.kept[k])];
        cur.y.swap(yn);
        if (lv.rows_only)
            continue;
        std::vector<double> Xn(static_cast<std::size_t>(lv.after.vec_len), 0.0), Sn(std::size_t(lv.after.vec_len), 0.0);
        for (const LiftPart &part : lv.parts)
        {
            restrict_part(part, lv.before, lv.after, cur.X.data(), Xn.data());
            restrict_part(part, lv.before, lv.after, cur.S.data(), Sn.data());
        }
        cur.X.swap(Xn);
        cur.S.swap(Sn);
    }
    return cur;
}

Residuals residuals(const ProblemData &P, const std::vector<double> &X, const std::vector<double> &y, const std::vector<double> &S)
{
    const i64 n = P.vec_len(), m = P.num_constraints();
    if (static_cast<i64>(X.size()) != n || static_cast<i64>(S.size()) != n || static_cast<i64>(y.size()) != m)
        throw std::invalid_argument("presolve::residuals: the iterate does not match the problem");
    std::vector<double> b(static_cast<std::size_t>(m), 0.0), C(static_cast<std::size_t>(n), 0.0);
    for (std::size_t q = 0; q < P.b.index.size(); q++)
        b[std::size_t(P.b.index[q])] += P.b.val[q];
    for (std::size_t q = 0; q < P.C.index.size(); q++)
        C[std::size_t(P.C.index[q])] += P.C.val[q];
    double rp2 = 0.0, nb2 = 0.0, dobj = 0.0;
    std::vector<double> rd(static_cast<std::size_t>(n));
    for (i64 i = 0; i < n; i++)
        rd[std::size_t(i)] = S[std::size_t(i)] - C[std::size_t(i)];
    for (i64 j = 0; j < m; j++)
    {
        double ax = 0.0;
        const double yj = y[std::size_t(j)];
        for (i64 e = P.At.colptr[std::size_t(j)]; e < P.At.colptr[std::size_t(j) + 1]; e++)
        {
            const i64 r = P.At.rowind[std::size_t(e)];
            const double v = P.At.val[std::size_t(e)];
            ax += v * X[std::size_t(r)];
            rd[std::size_t(r)] += v * yj;
        }
        const double res = ax - b[std::size_t(j)];
        rp2 += res * res;
        nb2 += b[std::size_t(j)] * b[std::size_t(j)];
        dobj += b[std::size_t(j)] * yj;
    }
    double rd2 = 0.0, nc2 = 0.0, pobj = 0.0;
    for (i64 i = 0; i < n; i++)
    {
        rd2 += rd[std::size_t(i)] * rd[std::size_t(i)];
        nc2 += C[std::size_t(i)] * C[std::size_t(i)];
        pobj += C[std::size_t(i)] * X[std::size_t(i)];
    }
    Residuals r;
    r.norm_b = std::sqrt(nb2);
    r.norm_C = std::sqrt(nc2);
    r.eta_p = std::sqrt(rp2) / (1.0 + r.norm_b);
    r.eta_d = std::sqrt(rd2) / (1.0 + r.norm_C);
    r.pobj = pobj;
    r.dobj = dobj;
    r.eta_g = std::abs(pobj - dobj) / (1.0 + std::abs(pobj) + std::abs(dobj));
    return r;
}

} // namespace presolve
} // namespace cuadmm
