/*

    external_validation.cu

    CPU implementation of ExternalValidator (see include/cuadmm/external_validation.h). Host code only.

    The eigenvalues come from LAPACK dsyevd (LP64). Builds that must not reference LAPACK, such as the MATLAB MEX
    binding (MATLAB's own LAPACK uses 64-bit integers and would interpose the symbol), define CUADMM_NO_LAPACK:
    evaluate() then throws, and solve() without validation (the MEX interface) is unaffected.

*/

#include "cuadmm_legacy/external_validation.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <thread>

#ifndef CUADMM_NO_LAPACK
extern "C" void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda, double *w,
                        double *work, const int *lwork, int *iwork, const int *liwork, int *info);
#endif

namespace
{

double norm2(const std::vector<double> &v)
{
    long double s = 0;
    for (double x : v)
        s += (long double)x * x;
    return std::sqrt((double)s);
}

// Smallest eigenvalue of the n x n symmetric matrix stored in svec form at v[offset..] (upper triangle column by
// column, off-diagonal entries multiplied by sqrt(2)); returns NaN if LAPACK fails.
double svec_min_eig(const double *v, long offset, int n, std::vector<double> &A, std::vector<double> &w,
                    std::vector<double> &work, std::vector<int> &iwork)
{
    A.assign((size_t)n * n, 0.0);
    w.assign(n, 0.0);
    const double is2 = 1.0 / std::sqrt(2.0);
    for (int c = 0; c < n; c++)
        for (int r = 0; r <= c; r++)
        {
            double x = v[offset + (long)c * (c + 1) / 2 + r];
            if (r != c)
                x *= is2;
            A[(size_t)c * n + r] = x;
            A[(size_t)r * n + c] = x;
        }
#ifdef CUADMM_NO_LAPACK
    throw std::runtime_error("external validation is not available in this build (compiled with CUADMM_NO_LAPACK)");
#else
    const char jobz = 'N', uplo = 'U';
    int lwork = -1, liwork = -1, info = 0;
    double wq = 0;
    int iq = 0;
    dsyevd_(&jobz, &uplo, &n, A.data(), &n, w.data(), &wq, &lwork, &iq, &liwork, &info);
    if (info != 0)
        return std::numeric_limits<double>::quiet_NaN();
    lwork = std::max(1, (int)wq);
    liwork = std::max(1, iq);
    if ((int)work.size() < lwork)
        work.resize(lwork);
    if ((int)iwork.size() < liwork)
        iwork.resize(liwork);
    dsyevd_(&jobz, &uplo, &n, A.data(), &n, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0)
        return std::numeric_limits<double>::quiet_NaN();
    return w.front();
#endif
}

bool le(double x, double tol) { return x <= tol; } // false for NaN: the comparisons fail closed

} // namespace

bool ValidationResult::better_than(const ValidationResult &o) const
{
    if (validated != o.validated)
        return validated;
    // B23: validated or not, snapshots are ranked by the maximum DIMACS error (the measure of the strict stage: cuSKY's
    // checker, with the normalizations 1 + ||b||_1 and 1 + ||C||_1); the practical merit, whose normalizers are
    // 1 + ||b||_2 and 1 + ||C||_2, decides only when neither snapshot has a finite DIMACS error
    const double a = std::isfinite(max_abs_dimacs) ? max_abs_dimacs : std::numeric_limits<double>::infinity();
    const double b = std::isfinite(o.max_abs_dimacs) ? o.max_abs_dimacs : std::numeric_limits<double>::infinity();
    if (std::isfinite(a) || std::isfinite(b))
        return a < b;
    return merit() < o.merit();
}

double ValidationResult::merit() const
{
    if (!finite)
        return std::numeric_limits<double>::infinity();
    const double v[6] = {primal_res, dual_res, relgap, X_cone_violation, dual_cone_violation, S_cone_violation};
    double m = 0.0;
    for (double x : v)
    {
        if (!std::isfinite(x))
            return std::numeric_limits<double>::infinity();
        m = std::max(m, x);
    }
    return m;
}

ExternalValidator::ExternalValidator(
    int vec_len, int con_num,
    const int *At_col_ptrs, const int *At_row_ids, const double *At_vals,
    int b_nnz, const int *b_indices, const double *b_vals,
    int C_nnz, const int *C_indices, const double *C_vals,
    const std::vector<char> &blk_types, const std::vector<int> &blk_sizes)
    : vec_len_(vec_len), con_num_(con_num), blk_types_(blk_types), blk_sizes_(blk_sizes)
{
    if (vec_len <= 0 || con_num <= 0 || blk_types.size() != blk_sizes.size())
        throw std::invalid_argument("ExternalValidator: invalid problem sizes");
    const int nnz = At_col_ptrs[con_num];
    At_col_ptrs_.assign(At_col_ptrs, At_col_ptrs + con_num + 1);
    At_row_ids_.assign(At_row_ids, At_row_ids + nnz);
    At_vals_.assign(At_vals, At_vals + nnz);
    b_.assign(con_num, 0.0);
    C_.assign(vec_len, 0.0);
    for (int k = 0; k < b_nnz; k++)
        b_[b_indices[k]] += b_vals[k];
    for (int k = 0; k < C_nnz; k++)
        C_[C_indices[k]] += C_vals[k];
    long offset = 0;
    for (size_t k = 0; k < blk_types_.size(); k++)
    {
        blk_offsets_.push_back(offset);
        const long n = blk_sizes_[k];
        offset += blk_types_[k] == 's' ? n * (n + 1) / 2 : n;
    }
    if (offset != vec_len)
        throw std::invalid_argument("ExternalValidator: the blocks do not match vec_len");
    norm_b_ = norm2(b_);
    norm_C_ = norm2(C_);
    // DIMACS normalizations, over the entries of the matrices (an svec off-diagonal entry is sqrt(2) C_ij): the sum
    // (cuSKY's checker, BRISK: the full symmetric matrix, so each off-diagonal entry counts twice) and the largest
    // absolute entry (node3); linear and free blocks as vectors
    long double b1 = 0, C1 = 0;
    norm_b_max_ = 0.0;
    for (double v : b_)
    {
        b1 += std::fabs(v);
        norm_b_max_ = std::max(norm_b_max_, std::fabs(v));
    }
    norm_C_max_ = 0.0;
    for (size_t k = 0; k < blk_types_.size(); k++)
    {
        const long off = blk_offsets_[k], n = blk_sizes_[k];
        if (blk_types_[k] == 's')
        {
            for (long c = 0; c < n; c++)
                for (long r = 0; r <= c; r++)
                {
                    const double v = std::fabs(C_[off + c * (c + 1) / 2 + r]);
                    const double entry = r == c ? v : v / std::sqrt(2.0);
                    C1 += r == c ? entry : 2 * (long double)entry;
                    norm_C_max_ = std::max(norm_C_max_, entry);
                }
        }
        else
            for (long i = off; i < off + n; i++)
            {
                C1 += std::fabs(C_[i]);
                norm_C_max_ = std::max(norm_C_max_, std::fabs(C_[i]));
            }
    }
    norm_b_1_ = (double)b1;
    norm_C_1_ = (double)C1;
}

ValidationResult ExternalValidator::evaluate(const double *X, const double *y, const double *S,
                                             const ValidationTolerances &tol, int threads) const
{
    ValidationResult r;
    r.finite = true;
    for (int i = 0; i < vec_len_ && r.finite; i++)
        r.finite = std::isfinite(X[i]) && std::isfinite(S[i]);
    for (int j = 0; j < con_num_ && r.finite; j++)
        r.finite = std::isfinite(y[j]);
    if (!r.finite)
    {
        r.validated = false;
        r.failed = "non-finite";
        return r;
    }

    // residuals and objectives
    std::vector<double> AX(con_num_, 0.0), Aty(vec_len_, 0.0);
    for (int j = 0; j < con_num_; j++)
        for (int k = At_col_ptrs_[j]; k < At_col_ptrs_[j + 1]; k++)
        {
            AX[j] += At_vals_[k] * X[At_row_ids_[k]];
            Aty[At_row_ids_[k]] += At_vals_[k] * y[j];
        }
    std::vector<double> rp(con_num_), rd(vec_len_), Z(vec_len_);
    for (int j = 0; j < con_num_; j++)
        rp[j] = AX[j] - b_[j];
    for (int i = 0; i < vec_len_; i++)
    {
        rd[i] = Aty[i] + S[i] - C_[i];
        Z[i] = C_[i] - Aty[i];
    }
    long double pobj = 0, dobj = 0;
    for (int i = 0; i < vec_len_; i++)
        pobj += (long double)C_[i] * X[i];
    for (int j = 0; j < con_num_; j++)
        dobj += (long double)b_[j] * y[j];
    r.pobj = (double)pobj;
    r.dobj = (double)dobj;
    r.primal_res = norm2(rp) / (1 + norm_b_);
    r.dual_res = norm2(rd) / (1 + norm_C_);
    r.relgap = std::fabs((double)(pobj - dobj)) / (1 + std::fabs((double)pobj) + std::fabs((double)dobj));
    r.kkt_full = std::max(r.primal_res, std::max(r.dual_res, r.relgap));

    // cones, per block (PSD blocks in parallel)
    const size_t nb = blk_types_.size();
    std::vector<double> lmin_X(nb, 0.0), lmin_Z(nb, 0.0), lmin_S(nb, 0.0), frob_X(nb, 0.0);
    std::vector<char> eig_ok(nb, 1);
    auto work_range = [&](size_t first, size_t last)
    {
        std::vector<double> A, w, work;
        std::vector<int> iwork;
        for (size_t k = first; k < last; k++)
        {
            const long off = blk_offsets_[k], n = blk_sizes_[k];
            if (blk_types_[k] == 's')
            {
                long double f = 0;
                for (long i = off; i < off + n * (n + 1) / 2; i++)
                    f += (long double)X[i] * X[i];
                frob_X[k] = std::sqrt((double)f);
                lmin_X[k] = svec_min_eig(X, off, (int)n, A, w, work, iwork);
                lmin_Z[k] = svec_min_eig(Z.data(), off, (int)n, A, w, work, iwork);
                lmin_S[k] = svec_min_eig(S, off, (int)n, A, w, work, iwork);
                eig_ok[k] = std::isfinite(lmin_X[k]) && std::isfinite(lmin_Z[k]) && std::isfinite(lmin_S[k]);
            }
            else if (blk_types_[k] == 'l')
            {
                long double f = 0;
                double mx = X[off], mz = Z[off], ms = S[off];
                for (long i = off; i < off + n; i++)
                {
                    f += (long double)X[i] * X[i];
                    mx = std::min(mx, X[i]);
                    mz = std::min(mz, Z[i]);
                    ms = std::min(ms, S[i]);
                }
                frob_X[k] = std::sqrt((double)f);
                lmin_X[k] = mx;
                lmin_Z[k] = mz;
                lmin_S[k] = ms;
            }
        }
    };
    threads = std::max(1, std::min<int>(threads, (int)nb));
    if (threads == 1)
        work_range(0, nb);
    else
    {
        // exceptions (e.g. std::bad_alloc) of a worker are rethrown here after every started thread has joined
        std::vector<std::exception_ptr> errors(threads);
        std::vector<std::thread> pool;
        std::exception_ptr spawn_error;
        try
        {
            for (int t = 0; t < threads; t++)
                pool.emplace_back([&, t]()
                                  {
                                      try
                                      {
                                          work_range(nb * t / threads, nb * (t + 1) / threads);
                                      }
                                      catch (...)
                                      {
                                          errors[t] = std::current_exception();
                                      } });
        }
        catch (...)
        {
            spawn_error = std::current_exception();
        }
        for (auto &th : pool)
            th.join();
        if (spawn_error)
            std::rethrow_exception(spawn_error);
        for (const std::exception_ptr &e : errors)
            if (e)
                std::rethrow_exception(e);
    }

    double worst_X = 0, worst_X_normb = 0, worst_Z = 0, worst_S = 0, min_X = INFINITY, min_Z = INFINITY, min_S = INFINITY, cert = 0;
    bool all_eig_ok = true;
    for (size_t k = 0; k < nb; k++)
    {
        if (blk_types_[k] == 'u')
            continue;
        all_eig_ok = all_eig_ok && eig_ok[k];
        min_X = std::min(min_X, lmin_X[k]);
        min_Z = std::min(min_Z, lmin_Z[k]);
        min_S = std::min(min_S, lmin_S[k]);
        worst_S = std::max(worst_S, std::max(0.0, -lmin_S[k]) / (1 + norm_C_));
        if (lmin_X[k] < 0)
            r.X_negative_blocks++;
        const double vX = std::max(0.0, -lmin_X[k]) / (1 + frob_X[k]);
        if (vX > worst_X)
        {
            worst_X = vX;
            r.X_worst_block = (int)k;
        }
        worst_X_normb = std::max(worst_X_normb, std::max(0.0, -lmin_X[k]) / (1 + norm_b_));
        worst_Z = std::max(worst_Z, std::max(0.0, -lmin_Z[k]) / (1 + norm_C_));
        if (blk_types_[k] == 's')
            cert += blk_sizes_[k] * std::min(0.0, lmin_Z[k]);
        else
            for (long i = blk_offsets_[k]; i < blk_offsets_[k] + blk_sizes_[k]; i++)
                cert += std::min(0.0, Z[i]); // entries of an optimal X in [0, 1]
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    r.X_cone_violation = all_eig_ok ? worst_X : nan;
    r.X_cone_violation_normb = all_eig_ok ? worst_X_normb : nan;
    r.dual_cone_violation = all_eig_ok ? worst_Z : nan;
    r.S_cone_violation = all_eig_ok ? worst_S : nan;
    r.min_eig_X = min_X;
    r.min_eig_Z = min_Z;
    r.min_eig_S = min_S;

    // DIMACS error measures as cuSKY's checker computes them: Z = C - A^T y (so err3 = 0), the sum normalization;
    // and the same errors with node3's max-abs normalization
    {
        long double xz = 0;
        for (int i = 0; i < vec_len_; i++)
            xz += (long double)X[i] * Z[i];
        // free variables: no cone on x_f, and their slack must vanish (lambda_min of the split pair (z_f, -z_f))
        double free_z = 0.0;
        for (size_t k = 0; k < nb; k++)
            if (blk_types_[k] == 'u')
                for (long i = blk_offsets_[k]; i < blk_offsets_[k] + blk_sizes_[k]; i++)
                    free_z = std::max(free_z, std::fabs(Z[i]));
        const double rp2 = norm2(rp);
        const double xviol = all_eig_ok ? std::max(0.0, -min_X) : nan;
        const double zviol = all_eig_ok ? std::max(std::max(0.0, -min_Z), free_z) : nan;
        const double den = 1 + std::fabs((double)pobj) + std::fabs((double)dobj);
        r.dimacs[0] = rp2 / (1 + norm_b_1_);
        r.dimacs[1] = xviol / (1 + norm_b_1_);
        r.dimacs[2] = 0.0;
        r.dimacs[3] = zviol / (1 + norm_C_1_);
        r.dimacs[4] = (double)(pobj - dobj) / den;
        r.dimacs[5] = (double)xz / den;
        r.err6_defined = r.dimacs[1] == 0.0 && r.dimacs[3] == 0.0;
        auto max_abs = [&](const double *e, int n)
        {
            double mx = 0.0;
            for (int j = 0; j < n; j++)
                mx = std::isfinite(e[j]) && std::isfinite(mx) ? std::max(mx, std::fabs(e[j])) : nan;
            return mx;
        };
        r.max_abs_dimacs = max_abs(r.dimacs, 6);
        const double node3[6] = {rp2 / (1 + norm_b_max_), xviol / (1 + norm_b_max_), 0.0, zviol / (1 + norm_C_max_),
                                 r.dimacs[4], r.dimacs[5]};
        r.max_abs_dimacs_node3 = max_abs(node3, 6);
    }
    r.certificate_lower_bound_conditional = (double)dobj + cert;

    std::string failed;
    auto check = [&](bool ok, const char *name)
    {
        if (!ok)
            failed += (failed.empty() ? "" : ",") + std::string(name);
    };
    check(le(r.primal_res, tol.primal), "primal");
    check(le(r.dual_res, tol.dual), "dual");
    check(le(r.relgap, tol.gap), "gap");
    check(le(r.X_cone_violation, tol.cone), "X_cone");
    check(le(r.dual_cone_violation, tol.dual_cone), "dual_cone");
    check(le(r.S_cone_violation, tol.s_cone), "S_cone");
    if (!all_eig_ok)
        check(false, "eig");
    r.failed = failed;
    r.validated = failed.empty();
    return r;
}
