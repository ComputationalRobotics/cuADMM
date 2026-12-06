# Options of cuADMM

Generated from the option table of `src/options/options.cc` (`cuadmm_exe --print-options markdown`). The command line, MATLAB and the C++ API use the same table; unknown names are errors.

| Option | CLI flag | Type | Default | Meaning |
|---|---|---|---|---|
| `algorithm.tau` | `--tau` | double | `1.618` | multiplier step length, in (0, 2) |
| `algorithm.max_iter` | `--max-iter` | int | `1000000` | maximum number of iterations |
| `algorithm.time_limit` | `--time-limit` | double | `inf` | seconds of iterations after which the solve stops, returning the best iterate |
| `algorithm.tol` | `--tol` | double | `1e-4` | internal stopping tolerance on eta = max(eta_p, eta_d, eta_g) |
| `penalty.policy` | `--policy` | enum (fixed, balance_freeze) | `balance_freeze` | balance_freeze: sigma follows the residual vote at the checks of the schedule 200:10,1000:25,5000:50,10000:200 (up to iteration: period; one check per 1000 iterations after that) and is frozen at penalty.freeze_iteration; fixed: sigma = penalty.sigma0 throughout |
| `penalty.sigma0` | `--sigma0` | double | `100` | initial sigma (scaled units) |
| `penalty.sigma_min` | `--sigma-min` | double | `1e-3` | lower bound of the updates (balance_freeze) |
| `penalty.sigma_max` | `--sigma-max` | double | `1e3` | upper bound of the updates (balance_freeze) |
| `penalty.factor` | `--factor` | double | `1.35` | step of an update: sigma * factor up, sigma / factor down (balance_freeze) |
| `penalty.freeze_iteration` | `--freeze-iteration` | int | `10000` | sigma keeps its current value from this iteration on (balance_freeze) |
| `linsys.backend` | `--backend` | enum (auto, cholmod, cudss, dense) | `auto` | normal-equation backend: auto = cholmod (CHOLMOD on the host; a dense factor on the GPU when it fits), dense (cuSOLVER Cholesky on the device), cudss (cuDSS, when compiled in) |
| `linsys.regularization` | `--regularization` | double | `1e-15` | added to the diagonal of AA^T |
| `linsys.presolve` | `--linsys-presolve` | bool | `false` | remove dependent constraint rows before the factorization (the dependent-row step of presolve.enabled alone) |
| `linsys.memory_fraction` | `--memory-fraction` | double | `0.25` | budget of a dense factor as a fraction of free memory |
| `presolve.enabled` | `--presolve` | bool | `false` | presolve (exact reductions, ported from cuSKY): empty, duplicate and dependent rows removed, facial reduction (constraints <A_i, X> = 0 with A_i semidefinite), PSD blocks split into index classes (aggregate sparsity; constraints entirely between classes removed); the solution is mapped back (postsolve) and measured on the problem as read |
| `presolve.empty_rows` | `--presolve-empty-rows` | bool | `true` | remove constraints without entries (b = 0) |
| `presolve.duplicate_rows` | `--presolve-duplicate-rows` | bool | `true` | remove constraints that are multiples of another (exact, or to 4 ulps) |
| `presolve.dependent_rows` | `--presolve-dependent-rows` | bool | `true` | remove linearly dependent constraints (peeling, then CHOLMOD on the core) |
| `presolve.facial_reduction` | `--presolve-facial-reduction` | bool | `true` | facial reduction on constraints <A_i, X> = 0 with A_i semidefinite |
| `presolve.split_blocks` | `--presolve-split-blocks` | bool | `true` | split PSD blocks along the components of their aggregate sparsity pattern; remove unused indices |
| `presolve.sign_symmetry` | `--presolve-sign-symmetry` | bool | `true` | with presolve.split_blocks: split PSD blocks further into the finest index classes such that every constraint lies within them or entirely between them (b = 0), and remove the latter (cuSKY's sign symmetry, generalized) |
| `presolve.max_passes` | `--presolve-max-passes` | int | `20` | passes of the reductions (the depth of the facial reduction) |
| `presolve.fr_max_support` | `--presolve-fr-max-support` | int | `64` | largest support of a non-diagonal facial certificate (eigenvalue test and face basis) |
| `presolve.fr_max_fill` | `--presolve-fr-max-fill` | double | `1.25` | a face with an orthonormal basis change is substituted only while nnz(A) grows by at most this factor |
| `presolve.dependent_max_lnz` | `--presolve-dependent-max-lnz` | double | `4e8` | the dependent-row factorization is skipped above this many nonzeros of its factor |
| `presolve.dual_delta` | `--presolve-dual-delta` | double | `0` | dual recovery of the faces: the dual slack is made semidefinite up to delta (1 + the largest absolute entry of C) per level of faces; 0: chosen from algorithm.tol (a tenth of it over the levels, then larger or smaller by the cone violation and rounding the recovery leaves) |
| `presolve.check_original` | `--presolve-check-original` | bool | `true` | stop only when the residuals of the problem as read (after the postsolve) and the cone violation of the recovered dual slack meet algorithm.tol |
| `certificate.block_bounds` | `--block-bounds` | double_list | `none` | per-block bounds R_b of the certified lower bound (comma-separated, one per block; a negative entry: no bound for that block, the bound is then unavailable) |
| `certificate.trace_bound` | `--trace-bound` | double | `none` | the same bound R for every block (paper eq. 30) |
| `certificate.trace_bound_scale` | `--trace-bound-scale` | double | `none` | R_b = f n_b for PSD blocks of size n_b, f for the entries of l and u blocks |
| `validation.interval` | `--validation-interval` | int | `0` | validation-aware stopping: validate every n iterations on the CPU with the original data and stop only on a validated snapshot (0: off) |
| `validation.tol` | `--validation-tol` | double | `algorithm.tol` | tolerance of every external criterion |
| `validation.threads` | `--validation-threads` | int | `1` | CPU threads of the external validation |
| `validation.strict_dimacs_tol` | `--strict-dimacs-tol` | double | `0` | after the validated criteria, continue until max |DIMACS error| <= x (0: stop at the criteria); the DIMACS errors of cuSKY's checker: sum normalization, Z = C - A^T y |
| `validation.checkpoint_iterations` | `--checkpoint-iterations` | int_list | `none` | iterations with an extra validation snapshot |
| `validation.checkpoint_dir` | `--checkpoint-dir` | string | `none` | save X.txt, y.txt, S.txt of those snapshots in <dir>/iter_<k> |
| `validation.final_save_dir` | `--final-save-dir` | string | `none` | save the final snapshot of a solve that ends at a safety limit |
| `validation.history_file` | `--validation-history` | string | `none` | one CSV line per external validation |
| `io.format` | `--format` | enum (auto, h5, sdpa, sedumi, sdpt3, mosek, txt) | `auto` | input format (auto: from the extension and the .mat variables) |
| `io.sense` | `--sense` | enum (min, max) | `from the file` | objective sense (required for MOSEK files without a sense variable) |
| `io.simplify` | `--simplify` | bool | `true` | 1x1 and diagonal-only PSD blocks become l blocks (reported); never for TXT input |
| `io.warm_start_dir` | `--warm-start-dir` | string | `none` | read X.txt, y.txt, S.txt (dense, one value per line) from this directory |
| `io.warm_start` | `--warm-start` | bool | `false` | read X.txt, y.txt, S.txt from the problem directory (TXT input) |
| `io.save_dir` | `--save-dir` | string | `none` | write the returned X, y, S (and certificate.txt) in the input's convention |
| `io.save_format` | `--save-format` | string | `input's` | convention of the written solution: txt, h5, sdpa, sedumi, sdpt3, mosek (default: the input's) |
| `output.verbosity` | `--verbosity` | int | `1` | 0: quiet, 1: the iteration table, 2: details |
| `output.history` | `--history` | string | `none` | per-iteration CSV (17 significant digits) |
| `output.summary` | `--summary` | string | `none` | append a one-line JSON summary of the run |
| `output.sigma_log` | `--sigma-log` | string | `none` | one CSV line per sigma change |
| `output.tag` | `--tag` | string | `none` | label copied to the summary |
| `psd.small_max` | `--psd-small-max` | int | `32` | largest small PSD block (batched Jacobi; at most 32) |
| `psd.medium_max` | `--psd-medium-max` | int | `1000` | largest medium PSD block (batched or streamed EVD); the larger blocks form the large tier |
| `psd.medium_batch_min` | `--psd-medium-batch-min` | int | `2` | medium size groups with at least this many blocks use the batched EVD (0: never) |
| `psd.medium_streams` | `--psd-medium-streams` | int | `15` | CUDA streams of the medium eigendecompositions (>= 1) |
| `psd.large.memory_budget` | `--psd-large-memory-budget` | double | `0.9` | fraction of free memory for the large tier |
| `psd.large.warmup` | `--psd-warmup` | enum (none, composite_fp16) | `composite_fp16` | low-precision warm-up of the large blocks of at least warmup.min_size: the FP16 composite filter until eta < switch_tol |
| `psd.large.warmup.min_size` | `--psd-warmup-min-size` | int | `5000` | smallest large block that gets the warm-up |
| `psd.large.warmup.switch_tol` | `--psd-warmup-switch-tol` | double | `1e-2` | the warm-up ends at the first iteration with eta below this |
| `psd.large.warmup.switch_iter` | `--psd-warmup-switch-iter` | int | `5000` | or after this many iterations |
| `psd.medium.max_batch` | `--psd-medium-max-batch` | int | `0` | blocks per batched EVD call of a medium size group (0: the whole group) |
| `psd.lowrank.enabled` | `--psd-lowrank-enabled` | bool | `true` | LOBPCG for large blocks of low positive or negative rank |
| `psd.lowrank.start_iter` | `--psd-lowrank-start-iter` | int | `2` | first iteration of the low-rank analysis for blocks without a warm-up (warm-up blocks: the end of the warm-up) |
| `psd.lowrank.reevaluate` | `--psd-lowrank-reevaluate` | int | `100` | exact EVD with rank analysis every this many iterations |
| `psd.lowrank.ratio` | `--psd-lowrank-ratio` | double | `0.05` | low-rank threshold as a fraction of n (LOBPCG while 0 < rank < ratio * n); sizes the warm start, ceil(n * ratio * relaxation) columns |
| `psd.lowrank.relaxation` | `--psd-lowrank-relaxation` | double | `1.2` | eigenpairs requested: ceil(relaxation * rank) |
| `psd.lowrank.max_iter` | `--psd-lowrank-max-iter` | int | `20` | LOBPCG iterations |
| `psd.lowrank.tol` | `--psd-lowrank-tol` | double | `1e-5` | LOBPCG convergence tolerance (absolute) |
| `psd.lowrank.rank_rtol` | `--psd-lowrank-rank-rtol` | double | `1e-8` | rank tolerance relative to max |lambda| |
| `psd.lowrank.rank_stop_factor` | `--psd-lowrank-rank-stop-factor` | double | `1e-3` | rank tolerance floor as a fraction of the stopping tolerance |
| `psd.composite.margin` | `--psd-composite-margin` | double | `1.05` | safety margin on the Lanczos estimate of the composite filter |
| `psd.composite.lanczos_steps` | `--psd-composite-lanczos-steps` | int | `20` | Lanczos steps of the norm estimate |
| `psd.composite.norm_slack` | `--psd-composite-norm-slack` | double | `1e-2` | norm test slack of the composite result |
| `psd.trace` | `--psd-trace` | string | `none` | one JSON line per rank analysis of a large PSD block (eigenvalue counts of the projection input, mode), LOBPCG and composite rejection and warm-up switch, and per-block totals at the end |
| `seed` | `--seed` | int | `0` | seed of the deterministic generators (the Lanczos start vectors) |
| `gpu.device` | `--device` | int | `0` | CUDA device of the solver |
