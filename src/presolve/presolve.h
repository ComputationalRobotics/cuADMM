/*

    presolve/presolve.h

    The presolve of cuADMM: exact reductions of the problem as read (ProblemData, svec form), ported from the presolve
    of cuSKY (BRISK 1.6.5) and adapted to what a first-order method on a GPU needs, and the postsolve that maps the
    solution of the reduced problem back to the problem as read, where it is measured.

        min <C, X>  s.t.  A(X) = b,  X in K = Free x Nonnegative x PSD blocks

    What an ADMM pays for, and what the reductions remove:
      - the y-step factors A A^T once (CHOLMOD) and solves with it every iteration: dependent rows make A A^T
        singular (today regularized by 1e-15 I); duplicate and dependent rows are removed, with a proof;
      - the cone step is an eigendecomposition of every PSD block every iteration: a block whose aggregate sparsity
        pattern (the union of C and all A_i) splits into connected components is split into smaller blocks exactly,
        indices that no data touch are removed, and 1x1 components become nonnegative variables;
      - the convergence of ADMM degrades without strict feasibility: a constraint <A_i, X> = 0 with A_i a nonzero
        semidefinite matrix (a facial-reduction certificate) restricts X to a face, which is substituted (index
        deletion for diagonal certificates, an orthonormal basis of the face otherwise), repeatedly (depth > 1);
      - the sparsity of A is what makes the ADMM scale: a face whose basis would fill A beyond presolve.fr_max_fill
        (e.g. e'Xe = 0 on a large block: every constraint would become dense) is not substituted, and the reductions
        that need a factorization run on the core of the rows left after peeling (rows with a private position cannot
        be dependent), within a budget;
      - the bases of the substituted faces are orthonormal, so the Frobenius geometry in which the ADMM projects is
        that of the problem as read (a sparse non-orthogonal basis, as an interior-point method may use, would change
        the conditioning of every projection).

    Exactness: duplicate rows are proven exact multiples (exact products, presolve/exact.h); a facial certificate is
    a row with b_i = 0 exactly whose parts are diagonal with one sign (exact) or semidefinite by an eigenvalue test on
    a small support; dependent rows are reproduced by the kept rows to presolve.span_tol and their right-hand sides are
    consistent to presolve.consistency_tol (else nothing is removed). The postsolve then measures the lifted solution
    on the problem as read, so whatever the reductions did is visible in the residuals that are reported.

    Postsolve (Postsolve::lift): X = T X_r T' block by block; y = 0 on removed rows; the multipliers of the facial
    rows recovered as cuSKY does (y_r = -s t with the smallest t that makes the dual slack semidefinite up to a delta
    per level, by the Schur complement on the face and its complement; Postsolve::lift_scored chooses delta for the
    tolerance of the solve, since the ADMM's reduced slack is singular on the range of X and t grows as delta
    shrinks); S = C - A'y on the parts the reductions removed and the reduced S on the face, so that the dual residual
    of the problem as read equals that of the reduced problem.

*/

#ifndef CUADMM_PRESOLVE_PRESOLVE_H
#define CUADMM_PRESOLVE_PRESOLVE_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cuadmm/problem.h"

namespace cuadmm
{
namespace presolve
{

struct Options
{
    bool empty_rows = true;        // rows with no entries (b = 0: removed; b != 0: infeasible, nothing is changed)
    bool duplicate_rows = true;    // exact multiples of another row (exact arithmetic)
    bool dependent_rows = true;    // linear combinations of other rows: peeling, then CHOLMOD on the core
    bool facial_reduction = true;  // faces of semidefinite constraints with b = 0
    bool split_blocks = true;      // aggregate sparsity: PSD blocks split into components, unused indices removed
    bool sign_symmetry = true;     // with split_blocks: the finest index classes such that every constraint lies within
                                   // them or entirely between them (b = 0); the latter are removed (contains cuSKY's
                                   // sign-symmetry reduction)
    int max_passes = 20;           // passes of the reductions (the depth of the facial reduction is at most this)
    int fr_max_support = 64;       // largest support of a non-diagonal facial certificate (eigenvalue test and basis)
    double fr_max_fill = 1.25;     // a face with a basis change is substituted only while nnz(A) grows by at most this factor
    double fr_eig_tol = 1e-12;     // eigenvalues below fr_eig_tol * max |eigenvalue| of a certificate count as zero
    double span_tol = 1e-10;       // a dependent row is reproduced by the kept rows to this relative accuracy
    double consistency_tol = 1e-12; // |b_i - implied b_i| <= consistency_tol * max(1, |b|_inf) for every removed row
    double dependent_max_lnz = 4e8; // the factorization of the core Gram matrix is skipped above this many nonzeros of L
    double regularization = 1e-15; // eps of the detection factorization (linsys.regularization)
    double dual_delta = 0.0;       // dual recovery: S >= -dual_delta (1 + max |C_ij|) I per level of faces; 0: chosen
                                   // from the tolerance of the solve (Postsolve::lift_scored)
    int verbosity = 1;             // 0: silent, 1: one line per reduction, 2: details
};

/// @brief What the presolve did (counts in the units of the problem as read).
struct Report
{
    bool changed = false;
    bool infeasible = false;         // a reduction proved the primal problem infeasible (nothing is changed then)
    std::string infeasible_reason;
    std::int64_t m_in = 0, m_out = 0, vec_len_in = 0, vec_len_out = 0, nnz_in = 0, nnz_out = 0;
    int blocks_in = 0, blocks_out = 0;
    std::int64_t largest_block_in = 0, largest_block_out = 0;
    double eig_cost_in = 0.0, eig_cost_out = 0.0; // sum of n^3 over the PSD blocks (the cone step's cost model)
    std::int64_t empty_rows = 0, duplicate_rows = 0, dependent_rows = 0;
    std::int64_t fr_rows = 0, fr_emptied_rows = 0, fr_psd_dims = 0, fr_lp_vars = 0;
    int fr_depth = 0, fr_basis_faces = 0, fr_rejected_fill = 0, fr_rejected_support = 0;
    std::int64_t split_blocks = 0, unused_indices = 0, lp_from_psd = 0, fixed_variables = 0;
    std::int64_t cross_rows = 0; // constraints entirely between index classes (sign symmetry, generalized)
    std::int64_t dependent_core_rows = -1; // rows left after peeling (-1: not run)
    double duplicate_consistency = 0.0, dependent_span_residual = 0.0, dependent_consistency = 0.0;
    std::string dependent_note;
    int passes = 0;
    double seconds = 0.0;
    std::vector<std::string> lines; // the log, one line per reduction
    std::string summary() const;    // one line
    std::string json() const;       // the summary as a JSON object
};

class Postsolve;

struct Result
{
    Report report;
    ProblemData reduced;                         // the reduced problem (empty when nothing changed)
    std::shared_ptr<const Postsolve> postsolve;  // null when nothing changed
};

/// @brief Runs the reductions. Never throws on a problem it cannot reduce (it reports why); throws
/// std::invalid_argument for malformed data (ProblemData::validate()).
Result run(const ProblemData &problem, const Options &options);

struct Iterate
{
    std::vector<double> X, y, S;
};

/// @brief What the dual recovery of the facial rows found.
struct LiftInfo
{
    int face_levels = 0;           // levels with facial rows
    double t_max = 0.0;            // the largest multiplier scale t (y_r = -s t / ||a_r||)
    double recovery_lambda_min = 0.0; // smallest eigenvalue of S on the blocks of the faces (after the recovery; 0 if none)
    int unchecked_blocks = 0;         // blocks of faces too large (> 10000) for the eigenvalue check of recovery_lambda_min
    double rounding = 0.0;            // bound on the rounding of S on the blocks of the faces: eps times the largest row
                                      // sum of the absolute values of the terms that form it (large multipliers t cancel)
    double delta = 0.0;               // the dual_delta of the lift (relative to 1 + max |C_ij|)
    int candidates = 0;               // lifts tried by lift_scored
};

// ---------------------------------------------------------------------------------------------- the record

/// @brief The layout of one level: blocks and their offsets in the svec vector.
struct Layout
{
    struct Block
    {
        ConeKind kind = ConeKind::Psd;
        std::int64_t n = 0;       // side of a PSD block, length of a free or nonnegative block
        std::int64_t offset = 0;  // in the svec vector
        std::int64_t len() const { return kind == ConeKind::Psd ? n * (n + 1) / 2 : n; }
    };
    std::vector<Block> blocks;
    std::int64_t vec_len = 0;
    static Layout of(const std::vector<ConeSpec> &cones);
    void finish(); // offsets and vec_len from the kinds and sizes
};

/// @brief Where one block of level l+1 (the source) goes in level l (the destination).
struct LiftPart
{
    enum class Kind { Identity, Select, Basis, DiagFromLp };
    Kind kind = Kind::Identity;
    int dst_block = 0, src_block = 0;
    // Select: PSD -> PSD (X_dst(idx_p, idx_q) = X_src(p, q)) or vector -> vector (x_dst[idx_j] = x_j);
    // DiagFromLp: a nonnegative block of level l+1 on the diagonal of a PSD block of level l: X_dst(idx_j, idx_j) = x_j
    std::vector<std::int64_t> idx;
    // Basis: X_dst = T X_src T', T (n_dst x n_src) by sparse columns
    std::vector<std::int64_t> tp, ti;
    std::vector<double> tv;
};

/// @brief The data of a PSD block at a level with facial rows, saved for the dual recovery.
struct FaceBlock
{
    int block = 0;              // at level l
    std::int64_t n = 0;         // its size at level l
    int part = -1;              // the LiftPart of level l whose destination it is, which holds the face T (n x n',
                                // orthonormal columns); -1: the whole block was removed
    std::int64_t n_face = 0, r = 0;
    // the orthonormal complement W (n x r) by sparse columns
    std::vector<std::int64_t> wp, wi;
    std::vector<double> wv;
    // the block's part of C and of every row of level l that touches it, as symmetric matrix entries (p <= q,
    // matrix units, not svec): C: (cp, cq, cv); rows: CSC with one column per entry of `rows`
    std::vector<std::int64_t> cp, cq;
    std::vector<double> cv;
    std::vector<std::int64_t> rows, rp, rpp, rqq; // rows (level l indices), column pointers, (p, q) of the entries
    std::vector<double> rv;
};

/// @brief Nonnegative variables of level l fixed to zero by facial rows.
struct FaceLp
{
    int block = 0;                      // nonnegative block at level l
    std::vector<std::int64_t> vars;     // local indices in that block
    std::vector<double> c;              // their costs
    // per variable: the rows of level l with an entry on it (CSC)
    std::vector<std::int64_t> vp, vrow;
    std::vector<double> vval;
};

/// @brief One level of the reductions: the problem of level l maps to that of level l+1.
struct Level
{
    std::string what;
    Layout before, after;
    std::int64_t m_before = 0;
    std::vector<std::int64_t> kept;           // row k of level l+1 = row kept[k] of level l
    std::vector<std::int64_t> face_rows;      // rows of level l removed as facial certificates
    std::vector<double> face_coef;            // y_r = face_coef_r * t (= -s_r / ||a_r||)
    std::vector<LiftPart> parts;              // one per block of level l+1
    std::vector<std::int64_t> dropped_c_index; // entries of C of level l outside the image of the parts (S = C there)
    std::vector<double> dropped_c_val;
    std::vector<FaceBlock> faces;
    std::vector<FaceLp> face_lp;
    bool rows_only = true; // the vector layout is unchanged (parts unused)
};

class Postsolve
{
public:
    std::vector<Level> levels; // level 0 is the problem as read
    std::int64_t vec_len_original = 0, m_original = 0, vec_len_reduced = 0, m_reduced = 0;
    double dual_delta = 0.0;   // > 0: the fixed delta of the dual recovery; 0: lift_scored chooses it
    double c_max_abs = 0.0;    // max |C_ij| of the problem as read (the scale of dual_delta)
    double c_norm = 0.0;       // ||C|| (svec) of the problem as read (the scale of the cone violation)
    int face_levels = 0;       // levels with facial rows

    /// @brief The reduced iterate (in the units of the reduced problem as returned by the solver: X, y, S of the
    /// reduced problem) mapped to the problem as read; the dual recovery of the faces makes S semidefinite up to
    /// delta (1 + max |C_ij|) per level (delta <= 0: dual_delta, or 1e-10 when that is 0).
    Iterate lift(const std::vector<double> &X, const std::vector<double> &y, const std::vector<double> &S, LiftInfo *info = nullptr,
                 double delta = -1.0) const;
    /// @brief lift() with the delta of the dual recovery chosen for a solve to tol (dual_delta = 0): first a tenth of
    /// tol over the levels of faces, then, while the cone violation of S (with its rounding bound) stays above a tenth
    /// of tol, larger deltas when rounding dominates (the multipliers t are large) and smaller ones otherwise; the lift
    /// with the smallest violation is returned. With dual_delta > 0 or without faces: lift() once.
    Iterate lift_scored(const std::vector<double> &X, const std::vector<double> &y, const std::vector<double> &S, double tol,
                        LiftInfo *info = nullptr) const;
    /// @brief The cone violation of S that the dual recovery leaves, with its rounding bound, relative to 1 + ||C||.
    double recovery_violation(const LiftInfo &info) const;
    /// @brief An iterate of the problem as read mapped to the reduced problem (a warm start): X and S restricted to
    /// the faces (T' X T), y restricted to the kept rows.
    Iterate restrict(const Iterate &in) const;
};

/// @brief The residuals of an iterate of a problem, as the engine defines them (svec norms):
/// eta_p = ||A X - b|| / (1 + ||b||), eta_d = ||A'y + S - C|| / (1 + ||C||), eta_g = |pobj - dobj| / (1 + |pobj| + |dobj|).
struct Residuals
{
    double eta_p = 0.0, eta_d = 0.0, eta_g = 0.0, pobj = 0.0, dobj = 0.0;
    double norm_b = 0.0, norm_C = 0.0; // ||b||, ||C|| (svec)
    double cone_s = 0.0; // set by the caller: the cone violation of S that the dual recovery leaves (recovery_violation)
    double eta() const { return eta_p > eta_d ? (eta_p > eta_g ? eta_p : eta_g) : (eta_d > eta_g ? eta_d : eta_g); }
    double kkt() const { return eta() > cone_s ? eta() : cone_s; } // what the stopping test of the presolve compares to tol
};
Residuals residuals(const ProblemData &problem, const std::vector<double> &X, const std::vector<double> &y, const std::vector<double> &S);

} // namespace presolve
} // namespace cuadmm

#endif // CUADMM_PRESOLVE_PRESOLVE_H
