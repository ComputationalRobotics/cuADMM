/*

    solver_facade.cu

    The Solver facade over the ported engine SDPSolver (src/legacy/): setup() maps SolverOptions and ProblemData
    onto the engine's init(), the cones and the normal-equation backend; solve() runs the ADMM loop of the algorithm
    layer (admm::AdmmSolver) and collects a SolveResult.

    Option mapping:
      algorithm.*                             -> the loop (tau, max_iter, tol, time limit)
      penalty.*                               -> the penalty policy (admm::make_penalty_policy), sigma_0 of init()
      psd.large.warmup none                   -> initial = final = EIG_FP64; the low-rank analysis starts at
                                                 psd.lowrank.start_iter (the PSD cone's LargeBlockPolicy, Phase 6a)
      psd.large.warmup composite_fp16         -> initial COMPOSITE_FP16 when a large block reaches warmup.min_size
                                                 (the engine's warm-up workspaces), final EIG_FP64; the policy ends
                                                 the warm-up at psd.large.warmup.switch_iter / switch_tol per block
      psd.lowrank.enabled, psd.medium_streams, psd.medium_batch_min -> use_lobpcg, eig_stream_num_per_gpu, medium_batch_min_count
      validation.*                            -> ValidationConfig (checkpoints and the final snapshot written here)

*/

#include "cuadmm/solver.h"

#include "cone/cone_product.h"
#include "cone/psd/psd_cone.h"
#include "core/stream_pool.h"
#include "core/workspace_arena.h"
#include "linsys/direct/cholmod/cholmod_solver.h"
#include "linsys/direct/dense/dense_cusolver_solver.h"
#ifdef CUADMM_HAVE_CUDSS
#include "linsys/direct/cudss/cudss_solver.h"
#endif
#include "presolve/presolve.h"
#include "problem/presolve.h"
#include "termination/certificate.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "admm/admm_solver.h"
#include "cuadmm_legacy/solver.h"
#include "report/observers.h"
#include "report/writers.h"
#include "termination/best_iterate_tracker.h"
#include "termination/stopping_rule.h"

namespace cuadmm
{

struct Solver::Impl
{
    SolverOptions options;
    std::unique_ptr<SDPSolver> engine;
    bool is_setup = false;
    bool first_solve = true;
    // problem data as the engine takes it (32-bit), kept for the lifetime of the solver
    int vec_len = 0, con_num = 0;
    std::vector<int> at_colptr, at_rowind, b_index, c_index, blk_sizes;
    std::vector<double> at_val, b_val, c_val;
    std::vector<char> blk_types;
    Sense sense = Sense::Minimize;
    double objective_offset = 0.0;
    std::string source_format;
    std::size_t num_blocks = 0;
    bool has_free_block = false;
    cone::PsdConeConfig psd_config; // the PSD cone's policy and projector settings (Phase 6a)
    std::unique_ptr<core::StreamPool> pool;   // the named streams (Phase 6b)
    core::WorkspaceArena arena;               // the workspace regions of the cones (Phase 6b), committed at setup
    std::size_t memory_plan_bytes = 0;        // device memory in use after setup (the plan the peak is measured against)
    std::string linsys_name;                  // the normal-equation backend in use (Phase 7)
    std::unique_ptr<problem::RowMap> row_map; // the presolve's row map when rows were removed (Phase 7)
    int presolve_removed = 0;
    std::string presolve_message;
    // the presolve (presolve.enabled): the postsolve record and the problem as read when the presolve changed it
    bool presolve_ran = false;
    presolve::Report presolve_report;
    std::shared_ptr<const presolve::Postsolve> post;
    std::unique_ptr<ProblemData> original;
    std::vector<std::shared_ptr<report::IterationObserver>> observers;
    std::unique_ptr<admm::PenaltyPolicy> penalty; // built at setup from the options; reset at every solve
    std::unique_ptr<cone::ConeProduct> cones;      // the product cone of the problem (Phase 5), on the engine's tiers
};

namespace
{

int checked_int(std::int64_t v, const char *what)
{
    if (v < 0 || v > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string(what) + " = " + std::to_string(v) +
                                    " does not fit the 32-bit indexing of the current engine (plan: 64-bit sizes are a later phase)");
    return static_cast<int>(v);
}

std::vector<double> device_to_host(const DeviceDenseVector<double> &v)
{
    std::vector<double> h(v.size);
    if (v.size > 0)
        CHECK_CUDA(cudaMemcpy(h.data(), v.vals, sizeof(double) * v.size, cudaMemcpyDeviceToHost));
    return h;
}

std::string validation_csv(const SDPSolver &s)
{
    std::ostringstream f;
    f << std::setprecision(17)
      << "iter,time_s,sigma,trigger,checkpoint,internal_kkt,internal_errRp,internal_errRd,internal_relgap,primal_res,dual_res,"
         "relgap,kkt_full,pobj,dobj,X_cone_violation,X_cone_violation_normb,dual_cone_violation,min_eig_X,min_eig_Z,"
         "X_negative_blocks,finite,validated,failed,validation_s,callback_s,S_cone_violation,min_eig_S,"
         "dimacs1,dimacs2,dimacs3,dimacs4,dimacs5,dimacs6,max_abs_dimacs,err6_defined,err4_z,err6_z\n";
    for (const ValidationRecord &v : s.validation_history)
    {
        const ValidationResult &r = v.result;
        f << v.iter << "," << v.time_s << "," << v.sigma << "," << v.trigger << "," << (v.checkpoint ? 1 : 0) << ","
          << v.internal_kkt << "," << v.internal_errRp << "," << v.internal_errRd << "," << v.internal_relgap << "," << r.primal_res << ","
          << r.dual_res << "," << r.relgap << "," << r.kkt_full << "," << r.pobj << "," << r.dobj << "," << r.X_cone_violation << ","
          << r.X_cone_violation_normb << "," << r.dual_cone_violation << "," << r.min_eig_X << "," << r.min_eig_Z << ","
          << r.X_negative_blocks << "," << (r.finite ? 1 : 0) << "," << (r.validated ? 1 : 0) << ",\"" << r.failed << "\","
          << v.validation_s << "," << v.callback_s << "," << r.S_cone_violation << "," << r.min_eig_S << ","
          << r.dimacs[0] << "," << r.dimacs[1] << "," << r.dimacs[2] << "," << r.dimacs[3] << "," << r.dimacs[4] << ","
          << r.dimacs[5] << "," << r.max_abs_dimacs << "," << (r.err6_defined ? 1 : 0) << "," << r.err4_z << "," << r.err6_z << "\n";
    }
    return f.str();
}

// the tolerance the dual recovery of the presolve's faces is made for: the tightest one the stop tests (with the
// external validation: its tolerance and the strict DIMACS one; else algorithm.tol)
double recovery_tol(const SolverOptions &o)
{
    if (o.validation.interval <= 0)
        return o.algorithm.tol;
    const double vt = o.validation.tol > 0.0 ? o.validation.tol : o.algorithm.tol;
    return o.validation.strict_dimacs_tol > 0.0 ? std::min(vt, o.validation.strict_dimacs_tol) : vt;
}

// the current iterate of the engine on the host, unscaled to the original units of the problem it solves
void host_iterate(SDPSolver &e, std::vector<double> &X, std::vector<double> &y, std::vector<double> &S)
{
    CHECK_CUDA(cudaDeviceSynchronize());
    X.resize(std::size_t(e.vec_len));
    S.resize(std::size_t(e.vec_len));
    y.resize(std::size_t(e.con_num));
    std::vector<double> nA(std::size_t(e.con_num));
    CHECK_CUDA(cudaMemcpy(X.data(), e.X.vals, sizeof(double) * e.vec_len, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(y.data(), e.y.vals, sizeof(double) * e.con_num, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(S.data(), e.S.vals, sizeof(double) * e.vec_len, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(nA.data(), e.normA.vals, sizeof(double) * e.con_num, cudaMemcpyDeviceToHost));
    for (int i = 0; i < e.vec_len; i++)
    {
        X[std::size_t(i)] *= e.bscale;
        S[std::size_t(i)] *= e.Cscale;
    }
    for (int j = 0; j < e.con_num; j++)
        y[std::size_t(j)] = y[std::size_t(j)] / nA[std::size_t(j)] * e.Cscale;
}

/// The internal KKT rule on the reduced problem, with the stop decided on the problem as read: when the internal
/// residual crosses its target, the iterate is mapped back (postsolve) and measured on the problem as read; the
/// solve stops when those residuals meet the tolerance, else the internal target is lowered and the solve goes on.
class PresolveKktRule final : public termination::StoppingRule
{
public:
    PresolveKktRule(double tol, double time_limit_s, std::function<presolve::Residuals()> original, bool verbose)
        : tol_(tol), internal_tol_(tol), time_limit_(time_limit_s), original_(std::move(original)), verbose_(verbose)
    {
    }
    std::string_view name() const override { return "internal_kkt_as_read"; }
    bool keeps_converged_iterate() const override { return true; } // the iterate that passed the check is returned
    std::optional<termination::StopDecision> check(int done, const admm::KktResiduals &r, double elapsed_s, bool at_cap) override
    {
        if (!r.finite())
            throw std::runtime_error("non-finite KKT residuals at iteration " + std::to_string(done) + ": errRp = " + std::to_string(r.eta_p) +
                                     ", errRd = " + std::to_string(r.eta_d) + ", pobj = " + std::to_string(r.pobj) + ", dobj = " + std::to_string(r.dobj));
        termination::StopDecision d;
        if (r.eta() < internal_tol_ && done >= next_check_)
        {
            const presolve::Residuals o = original_();
            checks++;
            if (o.kkt() < tol_)
            {
                d.reason = "internal_kkt";
                d.message = "Solver ended: converged (the residuals of the problem as read meet the tolerance)";
                d.converged = true;
                return d;
            }
            failures++;
            const double ratio = o.kkt() / std::max(r.eta(), 1e-300);
            const double next = std::max(std::min(0.5 * internal_tol_, 0.9 * tol_ / ratio), 1e-3 * tol_);
            if (verbose_)
                printf(" presolve: internal KKT %.2e < %.2e at iteration %d, but the problem as read has %.2e (eta_p %.1e eta_d %.1e eta_g %.1e, "
                       "cone violation of the recovered S %.1e): continuing to an internal %.2e\n",
                       r.eta(), internal_tol_, done, o.kkt(), o.eta_p, o.eta_d, o.eta_g, o.cone_s, next);
            internal_tol_ = next;
            next_check_ = done + std::max(10, done / 10); // at most one postsolve per tenth of the iterations once the target is low
        }
        if (at_cap)
        {
            d.reason = "max_iter";
            d.message = "Solver ended: maximum iteration reached";
            return d;
        }
        if (elapsed_s > time_limit_)
        {
            d.reason = "time_limit";
            d.message = "Solver ended: time limit reached";
            d.time_limit = true;
            return d;
        }
        return std::nullopt;
    }
    int checks = 0, failures = 0;

private:
    double tol_, internal_tol_, time_limit_;
    int next_check_ = 0;
    std::function<presolve::Residuals()> original_;
    bool verbose_;
};

} // namespace

Solver::Solver(SolverOptions options) : impl_(new Impl)
{
    options.validate();
    impl_->options = std::move(options);
}

Solver::~Solver() = default;

const SolverOptions &Solver::options() const { return impl_->options; }

void Solver::add_observer(std::shared_ptr<report::IterationObserver> observer) { impl_->observers.push_back(std::move(observer)); }

std::string Solver::linsys_backend() const
{
    if (!impl_->is_setup)
        return "";
    return impl_->linsys_name;
}

void Solver::setup(const ProblemData &problem_as_read)
{
    Impl &im = *impl_;
    const SolverOptions &o = im.options;
    problem_as_read.validate();
    im.penalty = admm::make_penalty_policy(o.penalty); // validates the policy parameters

    // the presolve (presolve.enabled): the engine solves the reduced problem; the problem as read is kept for the
    // postsolve, the residuals that are reported and the external validation
    im.presolve_ran = false;
    im.presolve_report = presolve::Report();
    im.post.reset();
    im.original.reset();
    presolve::Result presolved;
    if (o.presolve.enabled)
    {
        presolve::Options po;
        po.empty_rows = o.presolve.empty_rows;
        po.duplicate_rows = o.presolve.duplicate_rows;
        po.dependent_rows = o.presolve.dependent_rows;
        po.facial_reduction = o.presolve.facial_reduction;
        po.split_blocks = o.presolve.split_blocks;
        po.sign_symmetry = o.presolve.sign_symmetry;
        po.max_passes = o.presolve.max_passes;
        po.fr_max_support = o.presolve.fr_max_support;
        po.fr_max_fill = o.presolve.fr_max_fill;
        po.dependent_max_lnz = o.presolve.dependent_max_lnz;
        po.dual_delta = o.presolve.dual_delta;
        po.regularization = std::max(o.linsys.regularization, 1e-300);
        po.verbosity = o.output.verbosity;
        presolved = presolve::run(problem_as_read, po);
        im.presolve_ran = true;
        im.presolve_report = presolved.report;
        if (o.output.verbosity >= 1)
        {
            for (const std::string &line : presolved.report.lines)
                std::cout << " presolve: " << line << std::endl;
            std::cout << " " << presolved.report.summary() << std::endl;
        }
        if (presolved.report.changed)
        {
            im.post = presolved.postsolve;
            im.original.reset(new ProblemData(problem_as_read));
        }
    }
    const ProblemData &problem = im.post ? presolved.reduced : problem_as_read;

    // 32-bit arrays of the engine
    im.vec_len = checked_int(problem.vec_len(), "vec_len");
    im.con_num = checked_int(problem.num_constraints(), "the number of constraints");
    checked_int(problem.At.nnz(), "nnz(At)");
    im.at_colptr.assign(problem.At.colptr.begin(), problem.At.colptr.end());
    im.at_rowind.assign(problem.At.rowind.begin(), problem.At.rowind.end());
    im.at_val = problem.At.val;
    im.b_index.assign(problem.b.index.begin(), problem.b.index.end());
    im.b_val = problem.b.val;
    im.c_index.assign(problem.C.index.begin(), problem.C.index.end());
    im.c_val = problem.C.val;
    im.blk_types.clear();
    im.blk_sizes.clear();
    im.has_free_block = false;
    for (const ConeSpec &c : problem.cones)
    {
        im.blk_types.push_back(cone_code(c.kind)); // throws for the cones of Phase 9
        im.blk_sizes.push_back(checked_int(c.size, "a cone size"));
        im.has_free_block = im.has_free_block || c.kind == ConeKind::Free;
    }
    im.num_blocks = problem.cones.size();
    im.sense = problem.sense;
    im.objective_offset = problem.objective_offset;
    im.source_format = problem.source.format;
    if (!o.certificate.block_bounds.empty() && o.certificate.block_bounds.size() != im.num_blocks)
        throw std::invalid_argument("certificate.block_bounds: " + std::to_string(o.certificate.block_bounds.size()) + " bounds for " +
                                    std::to_string(im.num_blocks) + " blocks");

    // the presolve (plan Section 11.7): dependent constraint rows removed before the factorization, off by default
    im.row_map.reset();
    im.presolve_removed = 0;
    im.presolve_message.clear();
    if (o.linsys.presolve)
    {
        std::vector<double> b_dense(im.con_num, 0.0);
        for (std::size_t i = 0; i < im.b_index.size(); i++)
            b_dense[im.b_index[i]] = im.b_val[i];
        problem::PresolveOptions po;
        po.eps = o.linsys.regularization;
        const problem::PresolveResult pr = problem::presolve(im.con_num, im.vec_len, im.at_colptr.data(), im.at_rowind.data(), im.at_val.data(), b_dense.data(), po);
        im.presolve_message = pr.message;
        if (o.output.verbosity >= 1)
            std::cout << " presolve: " << pr.message << std::endl;
        if (pr.changed())
        {
            im.at_colptr = pr.at_colptr;
            im.at_rowind = pr.at_rowind;
            im.at_val = pr.at_val;
            im.b_index.clear();
            im.b_val.clear();
            for (int i = 0; i < pr.m; i++)
                if (pr.b[i] != 0.0)
                {
                    im.b_index.push_back(i);
                    im.b_val.push_back(pr.b[i]);
                }
            im.con_num = pr.m;
            im.presolve_removed = pr.removed_rows;
            im.row_map.reset(new problem::RowMap(pr.map));
        }
    }
    // the warm-up workspaces of the engine are allocated when some large block (n > psd.medium_max) gets the warm-up
    // (n >= psd.large.warmup.min_size); the per-block schedule is the PSD cone's LargeBlockPolicy
    bool any_warm_block = false;
    for (std::size_t b = 0; b < im.num_blocks; b++)
        any_warm_block = any_warm_block || (im.blk_types[b] == 's' && im.blk_sizes[b] > o.psd.medium_max && im.blk_sizes[b] >= o.psd.warmup_min_size);
    const ProjectionMethod initial = (o.psd.warmup == WarmupKind::CompositeFp16 && any_warm_block) ? ProjectionMethod::COMPOSITE_FP16 : ProjectionMethod::EIG_FP64;
    im.psd_config = cone::PsdConeConfig::from_options(o.psd, static_cast<unsigned long long>(o.seed));

    CHECK_CUDA(cudaSetDevice(o.gpu_device));
    // the tier cutoffs of the options (psd.small_max / psd.medium_max) for the block layout of the engine's init and
    // the tiers of the cones; the previous cutoffs are restored when setup() returns
    const TierLimitsScope tier_limits(o.psd.small_max, o.psd.medium_max);
    im.engine.reset(new SDPSolver());
    SDPSolver &e = *im.engine;
    e.medium_batch_min_count = o.psd.medium_batch_min;
    e.linsys_regularization = o.linsys.regularization;
    e.lobpcg_ratio = o.psd.lowrank_ratio; // sizes the LOBPCG warm start at init
    e.lobpcg_relaxation = o.psd.lowrank_relaxation;
    e.init(o.psd.medium_streams, im.vec_len, im.con_num,
           im.at_colptr.data(), im.at_rowind.data(), im.at_val.data(), static_cast<int>(im.at_val.size()),
           im.b_index.data(), im.b_val.data(), static_cast<int>(im.b_val.size()),
           im.c_index.data(), im.c_val.data(), static_cast<int>(im.c_val.size()),
           im.blk_types.data(), im.blk_sizes.data(), static_cast<int>(im.num_blocks),
           initial, ProjectionMethod::EIG_FP64,
           nullptr, nullptr, nullptr, // the warm start is handed over by solve()
           o.penalty.sigma0, o.psd.lowrank_enabled);
    core::StreamPoolConfig pool_config;
    pool_config.medium_streams = o.psd.medium_streams;
    im.pool.reset(new core::StreamPool(pool_config));
    im.arena.reset();
    im.cones.reset(new cone::ConeProduct(im.blk_types, im.blk_sizes, cone::ConeBuildContext{im.vec_len, &e, &im.psd_config, &im.arena, im.pool.get()}));
    // the memory plan (plan Section 10.4): the arena against the budget, then its one allocation
    {
        std::size_t free_bytes = 0, total_bytes = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
        const double mib = 1024.0 * 1024.0;
        const std::size_t planned = im.arena.planned_bytes();
        const double budget = o.psd.large_memory_budget * static_cast<double>(free_bytes);
        std::string tiers;
        if (cone::Cone *c = im.cones->cone(ConeKind::Psd))
            tiers = static_cast<cone::PsdCone *>(c)->memory_text();
        if (static_cast<double>(planned) > budget)
            throw std::runtime_error("the PSD workspaces need " + std::to_string(planned / mib) + " MiB, above the memory budget of " +
                                     std::to_string(budget / mib) + " MiB (psd.large.memory_budget " + std::to_string(o.psd.large_memory_budget) +
                                     " of the " + std::to_string(free_bytes / mib) + " MiB free):\n" + tiers + "\n" + im.arena.plan_text());
        im.arena.commit();
        CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
        im.memory_plan_bytes = total_bytes - free_bytes;
        if (o.output.verbosity >= 1)
            std::cout << " PSD memory plan: " << planned / mib << " MiB in the workspace arena (budget " << budget / mib << " MiB)\n"
                      << tiers << "\n  device memory in use after setup: " << im.memory_plan_bytes / mib << " MiB" << std::endl;
    }
    e.penalty = o.penalty;
    e.lanczos_seed = static_cast<unsigned long long>(o.seed);
    e.lobpcg_tol = o.psd.lowrank_tol;
    e.lobpcg_maxit = o.psd.lowrank_max_iter;
    e.time_limit = o.algorithm.time_limit;
    e.validation.interval = o.validation.interval;
    e.validation.tol = ValidationTolerances::all(o.validation.tol > 0 ? o.validation.tol : o.algorithm.tol);
    e.validation.threads = o.validation.threads;
    e.validation.checkpoint_iterations = o.validation.checkpoint_iterations;
    e.validation.strict_dimacs_tol = o.validation.strict_dimacs_tol;
    e.dimacs_kinds = problem.source.dimacs_kinds;
    e.validation_lift = nullptr;
    if (im.post && o.validation.interval > 0)
    {
        // the external validation measures the problem as read: its own validator on that data, and the lift of
        // every snapshot of the reduced problem (the checkpoints and the final snapshot are written as read too)
        const ProblemData &Q = *im.original;
        const int qn = checked_int(Q.vec_len(), "vec_len (as read)"), qm = checked_int(Q.num_constraints(), "the number of constraints (as read)");
        checked_int(Q.At.nnz(), "nnz(At) (as read)");
        std::vector<int> qcp(Q.At.colptr.begin(), Q.At.colptr.end()), qri(Q.At.rowind.begin(), Q.At.rowind.end());
        std::vector<int> qbi(Q.b.index.begin(), Q.b.index.end()), qci(Q.C.index.begin(), Q.C.index.end()), qsizes;
        std::vector<char> qtypes;
        for (const ConeSpec &c : Q.cones)
        {
            qtypes.push_back(cone_code(c.kind));
            qsizes.push_back(checked_int(c.size, "a cone size (as read)"));
        }
        e.external_validator.reset(new ExternalValidator(qn, qm, qcp.data(), qri.data(), Q.At.val.data(), static_cast<int>(qbi.size()), qbi.data(),
                                                         Q.b.val.data(), static_cast<int>(qci.size()), qci.data(), Q.C.val.data(), qtypes, qsizes));
        if (!Q.source.dimacs_kinds.empty())
            e.external_validator->set_dimacs_kinds(Q.source.dimacs_kinds);
        const std::shared_ptr<const presolve::Postsolve> post = im.post;
        const double vtol = recovery_tol(o);
        e.validation_lift = [post, vtol](std::vector<double> &X, std::vector<double> &y, std::vector<double> &S)
        {
            presolve::Iterate L = post->lift_scored(X, y, S, vtol);
            X.swap(L.X);
            y.swap(L.y);
            S.swap(L.S);
        };
        // the engine's host copies of the reduced data are not needed by this validator
        std::vector<int>().swap(e.host_At_col_ptrs);
        std::vector<int>().swap(e.host_At_row_ids);
        std::vector<double>().swap(e.host_At_vals);
        std::vector<int>().swap(e.host_b_idx);
        std::vector<double>().swap(e.host_b_vals);
        std::vector<int>().swap(e.host_C_idx);
        std::vector<double>().swap(e.host_C_vals);
    }
    if (!o.validation.checkpoint_dir.empty() || !o.validation.final_save_dir.empty())
    {
        const std::string checkpoint_dir = o.validation.checkpoint_dir, final_dir = o.validation.final_save_dir;
        e.validation.on_validation = [checkpoint_dir, final_dir](const ValidationRecord &rec, const std::vector<double> &X,
                                                                 const std::vector<double> &y, const std::vector<double> &S)
        {
            // the final snapshot of a solve that ends at a safety limit (the returned iterate is the best one)
            if (!final_dir.empty() && (rec.trigger == "time_limit" || rec.trigger == "max_iter"))
            {
                if (!report::write_snapshot_txt(final_dir, X, y, S))
                    throw std::runtime_error("could not write the final iterate to " + final_dir);
                std::ofstream(final_dir + "/iteration.txt") << rec.iter << "\n";
            }
            if (!rec.checkpoint || checkpoint_dir.empty())
                return;
            const std::string dir = checkpoint_dir + "/iter_" + std::to_string(rec.iter);
            if (!report::write_snapshot_txt(dir, X, y, S))
                throw std::runtime_error("could not write the checkpoint " + dir); // reported and counted by the engine
        };
    }
    // the normal-equation backend (plan Section 11.5): auto and cholmod keep the engine's CHOLMOD backend (today's rule
    // for the dense-factor variant); dense and cudss factorize the same system and replace it
    im.linsys_name = std::string(e.linsys->name());
    if (o.linsys.backend == LinsysBackend::Dense || o.linsys.backend == LinsysBackend::Cudss)
    {
        std::unique_ptr<linsys::NormalEquationSolver> alt;
        if (o.linsys.backend == LinsysBackend::Dense)
        {
            linsys::DenseCusolverSolver::Options d;
            d.memory_fraction = o.linsys.memory_fraction;
            alt.reset(new linsys::DenseCusolverSolver(im.pool->context(core::StreamRole::Main).cusolver, d));
        }
        else
        {
#ifdef CUADMM_HAVE_CUDSS
            linsys::CudssSolver::Options c;
            c.determinism_strict = true; // deterministic analysis and factorization
            alt.reset(new linsys::CudssSolver(c));
#else
            throw std::runtime_error("linsys.backend = cudss: this build has no cuDSS (configure with CUADMM_WITH_CUDSS=ON and CUDSS_ROOT)");
#endif
        }
        const linsys::NormalSystem sys = e.normal_system();
        alt->analyze(sys);
        e.linsys_factor = alt->factorize(sys);
        e.linsys_nnz_L = 0.0;
        im.linsys_name = std::string(alt->name());
        e.linsys = std::move(alt);
        if (o.output.verbosity >= 1)
            std::cout << " normal equations: " << im.linsys_name << " (" << e.linsys_factor.kind << ", " << e.linsys_factor.seconds << " s)" << std::endl;
    }
    im.is_setup = true;
    im.first_solve = true;
}

SolveResult Solver::solve(const WarmStart *warm_start)
{
    Impl &im = *impl_;
    if (!im.is_setup)
        throw std::logic_error("Solver::solve() before setup()");
    const SolverOptions &o = im.options;
    SDPSolver &e = *im.engine;

    bool rescale = !im.first_solve;
    WarmStart restricted; // the presolve: the warm start (as read) restricted to the reduced problem
    if (warm_start && im.post)
    {
        if (static_cast<std::int64_t>(warm_start->X.size()) != im.post->vec_len_original ||
            static_cast<std::int64_t>(warm_start->S.size()) != im.post->vec_len_original ||
            static_cast<std::int64_t>(warm_start->y.size()) != im.post->m_original)
            throw std::invalid_argument("warm start sizes do not match the problem");
        presolve::Iterate r = im.post->restrict(presolve::Iterate{warm_start->X, warm_start->y, warm_start->S});
        restricted.X.swap(r.X);
        restricted.y.swap(r.y);
        restricted.S.swap(r.S);
        restricted.sigma = warm_start->sigma;
        warm_start = &restricted;
    }
    if (warm_start)
    {
        if (static_cast<int>(warm_start->X.size()) != im.vec_len || static_cast<int>(warm_start->S.size()) != im.vec_len ||
            static_cast<int>(warm_start->y.size()) != (im.row_map ? im.row_map->m_full : im.con_num))
            throw std::invalid_argument("warm start sizes do not match the problem");
        CHECK_CUDA(cudaMemcpy(e.X.vals, warm_start->X.data(), sizeof(double) * im.vec_len, cudaMemcpyHostToDevice));
        if (im.row_map)
        {
            const std::vector<double> reduced = im.row_map->restrict(warm_start->y);
            CHECK_CUDA(cudaMemcpy(e.y.vals, reduced.data(), sizeof(double) * im.con_num, cudaMemcpyHostToDevice));
        }
        else
            CHECK_CUDA(cudaMemcpy(e.y.vals, warm_start->y.data(), sizeof(double) * im.con_num, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(e.S.vals, warm_start->S.data(), sizeof(double) * im.vec_len, cudaMemcpyHostToDevice));
        rescale = true; // original units: solve() scales them and recomputes the residuals
        e.sig = warm_start->sigma > 0 ? warm_start->sigma : o.penalty.sigma0;
    }
    else if (!im.first_solve)
    {
        // a cold start again: zero iterate in original units, rescaled by solve()
        CHECK_CUDA(cudaMemset(e.X.vals, 0, sizeof(double) * im.vec_len));
        CHECK_CUDA(cudaMemset(e.y.vals, 0, sizeof(double) * im.con_num));
        CHECK_CUDA(cudaMemset(e.S.vals, 0, sizeof(double) * im.vec_len));
        e.sig = o.penalty.sigma0;
    }
    im.first_solve = false;

    // the components of the algorithm layer (plan Section 7) on the engine's data
    e.stop_tol = o.algorithm.tol;
    admm::AdmmState state(e, *im.cones);
    termination::BestIterateTracker tracker(e);
    std::unique_ptr<termination::StoppingRule> rule;
    PresolveKktRule *presolve_rule = nullptr;
    if (o.validation.interval > 0)
        rule.reset(new termination::ValidatedRule(e, o.algorithm.tol, o.algorithm.time_limit));
    else if (im.post && o.presolve.check_original)
    {
        const presolve::Postsolve *post = im.post.get();
        const ProblemData *orig = im.original.get();
        SDPSolver *eng = &e;
        presolve_rule = new PresolveKktRule(
            o.algorithm.tol, o.algorithm.time_limit,
            [post, orig, eng, tol = o.algorithm.tol]()
            {
                std::vector<double> X, y, S;
                host_iterate(*eng, X, y, S);
                presolve::LiftInfo info;
                const presolve::Iterate L = post->lift_scored(X, y, S, tol, &info);
                presolve::Residuals res = presolve::residuals(*orig, L.X, L.y, L.S);
                res.cone_s = post->recovery_violation(info);
                return res;
            },
            o.output.verbosity >= 1);
        rule.reset(presolve_rule);
    }
    else
        rule.reset(new termination::InternalKktRule(o.algorithm.tol, o.algorithm.time_limit));
    report::ObserverSet observers;
    observers.add(std::make_shared<report::ConsoleObserver>(o.output.verbosity));
    std::shared_ptr<report::HistoryObserver> history = std::make_shared<report::HistoryObserver>();
    observers.add(history);
    for (const std::shared_ptr<report::IterationObserver> &ob : im.observers)
        observers.add(ob);
    admm::RunConfig cfg;
    cfg.max_iter = o.algorithm.max_iter;
    cfg.tol = o.algorithm.tol;
    cfg.tau = o.algorithm.tau;
    cfg.verbose = o.output.verbosity >= 1;
    admm::AdmmSolver loop(state, *im.penalty, *rule, tracker, observers, cfg);
    loop.run(e.sig, rescale);

    SolveResult r;
    r.stop_reason = e.stop_reason;
    r.converged = e.converged;
    if (e.stop_reason == "internal_kkt")
        r.status = Status::Converged;
    else if (e.stop_reason == "externally_validated")
        r.status = Status::Validated;
    else if (e.stop_reason == "strict_validated")
        r.status = Status::StrictValidated;
    else if (e.stop_reason == "time_limit")
        r.status = Status::TimeLimit;
    else if (e.stop_reason == "non_finite")
        r.status = Status::NonFinite;
    else
        r.status = Status::MaxIter;
    r.returned_best_iterate = e.returned_best_iterate || e.returned_best_external;
    r.best.X = device_to_host(e.X);
    r.best.y = device_to_host(e.y);
    if (im.row_map) // the presolve: y of the full problem, zeros on the removed rows
        r.best.y = im.row_map->expand(r.best.y);
    r.best.S = device_to_host(e.S);
    r.best.eta_p = e.errRp;
    r.best.eta_d = e.errRd;
    r.best.eta_g = e.relgap;
    r.best.pobj = e.pobj;
    r.best.dobj = e.dobj;
    r.reduced_eta_p = e.errRp;
    r.reduced_eta_d = e.errRd;
    r.reduced_eta_g = e.relgap;
    double cone_violation_x = e.errPSD_X, cone_violation_s = e.errPSD_S;
    if (im.post)
    {
        // the postsolve: the returned iterate of the reduced problem mapped back and measured on the problem as read
        const auto t_post = std::chrono::steady_clock::now();
        presolve::LiftInfo info;
        presolve::Iterate L = im.post->lift_scored(r.best.X, r.best.y, r.best.S, recovery_tol(o), &info);
        const presolve::Residuals ro = presolve::residuals(*im.original, L.X, L.y, L.S);
        r.best.X.swap(L.X);
        r.best.y.swap(L.y);
        r.best.S.swap(L.S);
        r.best.eta_p = ro.eta_p;
        r.best.eta_d = ro.eta_d;
        r.best.eta_g = ro.eta_g;
        r.best.pobj = ro.pobj;
        r.best.dobj = ro.dobj;
        // the cone violations on the problem as read, relative to its 1 + ||b|| and 1 + ||C||: off the faces the
        // lifted X and S have the eigenvalues of the reduced blocks (and zeros: the maps are orthonormal or index
        // selections), on the faces S is the recovered one (by interlacing its smallest eigenvalue is at most that of
        // the reduced S on the face, so the minimum of the two is exact when every face block was checked)
        const double min_x = -e.errPSD_X * e.norm_borg, min_s = std::min(-e.errPSD_S * e.norm_Corg, info.recovery_lambda_min);
        cone_violation_x = -std::min(min_x, 0.0) / (1.0 + ro.norm_b);
        cone_violation_s = -std::min(min_s, 0.0) / (1.0 + ro.norm_C);
        r.postsolve_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_post).count();
        r.presolve_dual_t = info.t_max;
        r.presolve_recovery_lambda_min = info.recovery_lambda_min;
        r.presolve_recovery_unchecked_blocks = info.unchecked_blocks;
        r.presolve_recovery_rounding = info.rounding / (1.0 + ro.norm_C);
        r.presolve_recovery_delta = info.delta;
        if (o.output.verbosity >= 1)
        {
            printf(" postsolve: the problem as read: eta_p %.3e, eta_d %.3e, eta_g %.3e, pobj %.10e, dobj %.10e (reduced problem: %.3e, %.3e, %.3e; %.3f s)\n",
                   ro.eta_p, ro.eta_d, ro.eta_g, ro.pobj, ro.dobj, e.errRp, e.errRd, e.relgap, r.postsolve_time_s);
            if (info.face_levels > 0)
                printf(" postsolve: duals of the facial rows recovered (%d level(s), delta %.1e of %d tried, t = %.3e); smallest eigenvalue of S on "
                       "their blocks %.3e, rounding bound %.1e\n",
                       info.face_levels, info.delta, info.candidates, info.t_max, info.recovery_lambda_min, info.rounding);
        }
    }
    if (presolve_rule)
    {
        r.presolve_original_checks = presolve_rule->checks;
        r.presolve_original_check_failures = presolve_rule->failures;
    }
    r.final = r.best; // the engine keeps only the returned iterate (Phase 4: BestIterateTracker keeps both)
    r.eta_p = r.best.eta_p;
    r.eta_d = r.best.eta_d;
    r.eta_g = r.best.eta_g;
    const double sign = im.sense == Sense::Maximize ? -1.0 : 1.0;
    r.pobj = sign * r.best.pobj + im.objective_offset;
    r.dobj = sign * r.best.dobj + im.objective_offset;
    r.cone_violation_X = cone_violation_x;
    r.cone_violation_S = cone_violation_s;
    r.y_solves = e.y_solves;
    r.setup_time_s = e.init_time;
    r.solve_time_s = e.solve_time;
    r.total_time_s = e.total_time;
    if (im.presolve_ran)
    {
        // the presolve belongs to the setup and the postsolve to the solve: both count in the total
        r.setup_time_s += im.presolve_report.seconds;
        r.total_time_s += im.presolve_report.seconds + r.postsolve_time_s;
    }
    r.validation_time_s = e.validation_time_s;
    r.peak_gpu_memory_bytes = e.peak_gpu_mem_bytes;
    r.memory_plan_bytes = im.memory_plan_bytes;
    r.penalty_policy = std::string(im.penalty->name());
    r.penalty_parameters_json = im.penalty->parameters_json();
    r.freeze_iteration = im.penalty->freeze_iteration();
    r.freeze_reason = im.penalty->freeze_reason();
    r.sigma0 = e.sigma0;
    r.sigma_final = e.sig;
    r.sigma0_original = e.sigma0 * e.bscale / e.Cscale;
    r.sigma_final_original = e.sig * e.bscale / e.Cscale;
    r.sigma_changes = e.sigma_changes;
    for (const SDPSolver::SigmaUpdate &u : e.sigma_log)
    {
        r.sigma_log.push_back({u.iter, u.old_sigma, u.new_sigma, u.rule, u.errRp, u.errRd, u.relgap, u.feasratio, u.prim_win, u.dual_win});
        if (u.iter > 10000)
            r.sigma_changes_after_1e4++;
        r.sigma_total_variation_log2 += std::abs(std::log2(u.new_sigma / u.old_sigma));
    }
    r.dual_block_min = e.dual_block_min;
    r.dual_cone_coef = e.dual_cone_coef;
    // the certificate (Phase 5: termination::Certificate on the product cone's measures, explicit per-block bounds, B24)
    {
        const std::vector<ConeKind> &kinds = im.cones->kinds();
        termination::CertificateResult cert;
        cert.dual_block_min = e.dual_block_min;
        cert.dual_cone_coef = e.dual_cone_coef;
        termination::Certificate::evaluate(cert, e.dobj, termination::Certificate::bounds_from_options(o.certificate, kinds, im.blk_sizes, false), kinds);
        r.certified_lower_bound = cert.lower_bound;
        r.certificate_missing_bounds = cert.missing_bounds;
        r.certificate_note = cert.note;
        termination::CertificateResult cert_scaled = cert;
        termination::Certificate::evaluate(cert_scaled, e.dobj, termination::Certificate::bounds_from_options(o.certificate, kinds, im.blk_sizes, true), kinds);
        r.certified_lower_bound_scaled = cert_scaled.lower_bound;
        // B24: with a free block the bound is valid only if |X_u| <= R_u holds for the bound applied to it
        r.certificate_conditional_on_free_bounds = cert.conditional_on_free_bounds || cert_scaled.conditional_on_free_bounds;
    }
    r.externally_validated = e.externally_validated_converged;
    r.practical_validated = e.practical_validated;
    r.strict_validated = e.strict_validated;
    r.first_validated_iteration = e.first_validated_iteration;
    r.first_practical_iteration = e.first_practical_iteration;
    r.first_strict_iteration = e.first_strict_iteration;
    r.validations = static_cast<int>(e.validation_history.size());
    r.best_max_abs_dimacs = e.validation_history.empty() ? std::numeric_limits<double>::quiet_NaN() : e.best_validation.result.max_abs_dimacs;
    if (!e.validation_history.empty())
        r.validation_history_csv = validation_csv(e);
    r.linsys_backend = linsys_backend();
    r.aat_supernodal = e.linsys_factor.supernodal;
    r.aat_nnz_L = e.linsys_nnz_L;
    r.aat_tiny_pivots = e.linsys_factor.tiny_pivots;
    r.aat_nonpositive_pivots = e.linsys_factor.nonpositive_pivots;
    r.presolve_removed_rows = im.presolve_removed;
    r.presolve_message = im.presolve_message;
    if (im.presolve_ran)
    {
        const presolve::Report &pr = im.presolve_report;
        r.presolve_applied = pr.changed;
        r.presolve_report_json = pr.json();
        r.presolve_log = pr.lines;
        r.presolve_time_s = pr.seconds;
        r.presolve_removed_rows = static_cast<int>(pr.m_in - pr.m_out);
        r.presolve_message = pr.summary();
    }
    r.lobpcg_calls = e.lobpcg_calls;
    r.lobpcg_fallbacks = e.lobpcg_fallbacks;
    r.composite_fallbacks = e.composite_fallbacks;
    r.warmup_switch_iteration = e.switched_proj_method && e.initial_proj_method == ProjectionMethod::COMPOSITE_FP16 ? e.switched_proj_method_iter : -1;
    r.jacobi_not_converged = e.jacobi_not_converged;
    // history of this solve, from the observer
    r.history = history->take();
    r.iterations = static_cast<int>(r.history.size());
    r.best.iteration = r.iterations;
    r.final.iteration = r.iterations;
    return r;
}

const char *name_of(Status s)
{
    switch (s)
    {
    case Status::Converged:
        return "converged";
    case Status::MaxIter:
        return "max_iter";
    case Status::TimeLimit:
        return "time_limit";
    case Status::NonFinite:
        return "non_finite";
    case Status::Validated:
        return "validated";
    case Status::StrictValidated:
        return "strict_validated";
    }
    return "?";
}

} // namespace cuadmm
