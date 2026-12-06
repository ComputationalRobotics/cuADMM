/*

    presolve/presolve_internal.h

    Shared pieces of the presolve and the postsolve: svec indexing, small dense linear algebra (LAPACK), the columns
    of the lift maps.

*/

#ifndef CUADMM_PRESOLVE_INTERNAL_H
#define CUADMM_PRESOLVE_INTERNAL_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "presolve/presolve.h"

extern "C" void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda, double *w, double *work,
                        const int *lwork, int *iwork, const int *liwork, int *info);
extern "C" void dsygvd_(const int *itype, const char *jobz, const char *uplo, const int *n, double *a, const int *lda, double *b,
                        const int *ldb, double *w, double *work, const int *lwork, int *iwork, const int *liwork, int *info);

namespace cuadmm
{
namespace presolve
{
namespace detail
{

using i64 = std::int64_t;
constexpr double kSqrt2 = 1.41421356237309504880168872420969808;

/// local svec index of (i, j) (either order): upper triangle, column by column
inline i64 svec_index(i64 i, i64 j)
{
    if (i > j)
        std::swap(i, j);
    return j * (j + 1) / 2 + i;
}

/// (i, j), i <= j, of the local svec index k
inline void svec_ij(i64 k, i64 &i, i64 &j)
{
    i64 jj = static_cast<i64>((std::sqrt(8.0 * static_cast<double>(k) + 1.0) - 1.0) / 2.0);
    while (jj > 0 && jj * (jj + 1) / 2 > k)
        jj--;
    while ((jj + 1) * (jj + 2) / 2 <= k)
        jj++;
    j = jj;
    i = k - jj * (jj + 1) / 2;
}

/// block of the global svec index g (blocks sorted by offset, none empty)
inline int block_at(const Layout &L, i64 g)
{
    int lo = 0, hi = static_cast<int>(L.blocks.size()) - 1;
    while (lo < hi)
    {
        const int mid = (lo + hi + 1) / 2;
        if (L.blocks[std::size_t(mid)].offset <= g)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

/// symmetric eigendecomposition (dsyevd): A (n x n, column-major) is overwritten by the eigenvectors, w ascending
inline void sym_eig(int n, std::vector<double> &A, std::vector<double> &w, bool vectors = true)
{
    w.assign(static_cast<std::size_t>(n), 0.0);
    if (n == 0)
        return;
    const char jobz = vectors ? 'V' : 'N', uplo = 'U';
    int lwork = -1, liwork = -1, info = 0, iq = 0;
    double wq = 0.0;
    dsyevd_(&jobz, &uplo, &n, A.data(), &n, w.data(), &wq, &lwork, &iq, &liwork, &info);
    lwork = std::max(1, static_cast<int>(wq) + 1);
    liwork = std::max(1, iq);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    dsyevd_(&jobz, &uplo, &n, A.data(), &n, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0)
        throw std::runtime_error("presolve: dsyevd failed (info " + std::to_string(info) + ", n " + std::to_string(n) + ")");
}

/// largest eigenvalue of K x = lambda B x (B positive definite); K and B are overwritten
inline double gen_eig_max(int n, std::vector<double> &K, std::vector<double> &B)
{
    if (n == 0)
        return 0.0;
    const int itype = 1;
    const char jobz = 'N', uplo = 'U';
    std::vector<double> w(static_cast<std::size_t>(n));
    int lwork = -1, liwork = -1, info = 0, iq = 0;
    double wq = 0.0;
    dsygvd_(&itype, &jobz, &uplo, &n, K.data(), &n, B.data(), &n, w.data(), &wq, &lwork, &iq, &liwork, &info);
    lwork = std::max(1, static_cast<int>(wq) + 1);
    liwork = std::max(1, iq);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    dsygvd_(&itype, &jobz, &uplo, &n, K.data(), &n, B.data(), &n, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0)
        throw std::runtime_error("presolve: dsygvd failed (info " + std::to_string(info) + ", n " + std::to_string(n) + ")");
    return w[std::size_t(n) - 1];
}

/// the columns of the map T (n_dst x n_src) of a PSD part: f(col, row, value) for every nonzero
template <class F>
void for_each_t(const LiftPart &part, i64 n_src, F &&f)
{
    if (part.kind == LiftPart::Kind::Identity)
    {
        for (i64 a = 0; a < n_src; a++)
            f(a, a, 1.0);
    }
    else if (part.kind == LiftPart::Kind::Select)
    {
        for (i64 a = 0; a < n_src; a++)
            f(a, part.idx[std::size_t(a)], 1.0);
    }
    else if (part.kind == LiftPart::Kind::Basis)
    {
        for (i64 a = 0; a < n_src; a++)
            for (i64 e = part.tp[std::size_t(a)]; e < part.tp[std::size_t(a) + 1]; e++)
                f(a, part.ti[std::size_t(e)], part.tv[std::size_t(e)]);
    }
    else
        throw std::logic_error("for_each_t: not a PSD-to-PSD part");
}

/// svec block (local, length n(n+1)/2) -> dense symmetric n x n (column-major)
inline void svec_to_dense(i64 n, const double *v, std::vector<double> &M)
{
    M.assign(std::size_t(n * n), 0.0);
    i64 k = 0;
    for (i64 j = 0; j < n; j++)
        for (i64 i = 0; i <= j; i++, k++)
        {
            const double x = i == j ? v[k] : v[k] / kSqrt2;
            M[std::size_t(i + j * n)] = x;
            M[std::size_t(j + i * n)] = x;
        }
}

/// dense symmetric n x n -> svec (the upper triangle, averaged with the lower one)
inline void dense_to_svec(i64 n, const std::vector<double> &M, double *v)
{
    i64 k = 0;
    for (i64 j = 0; j < n; j++)
        for (i64 i = 0; i <= j; i++, k++)
            v[k] = i == j ? M[std::size_t(i + j * n)] : 0.5 * (M[std::size_t(i + j * n)] + M[std::size_t(j + i * n)]) * kSqrt2;
}

} // namespace detail
} // namespace presolve
} // namespace cuadmm

#endif // CUADMM_PRESOLVE_INTERNAL_H
