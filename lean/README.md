# Lean 4 formalization

This directory contains Lean 4 proofs of the analysis in Section 5 and
Appendix A of the paper. Numbers below refer to the paper.

The package proves Theorem 5.6 (mixed-precision local error), its first-order
expansion Eq. (12), Corollary 5.7, Lemma A.1, Remark A.2, Lemma A.3, and
Theorem 5.8 (SGD convergence) for the GLM objective with the per-block radius
taken from Theorem 5.6. Like the paper's results, the formal statements are
conditional; the section "What remains a hypothesis" lists the conditions, and
the tables state how each formal statement relates to the statement in the
paper.

## Build

    bash prepare.sh
    lake exe cache get
    lake build

Run these commands from `lean/`. The toolchain and Mathlib are pinned to
`v4.35.0` to match Mean. `prepare.sh` fetches the revisions in
`lake-manifest.json` and applies the checked-in LeanFpAnalysis compatibility
patch. `lake exe cache get` downloads prebuilt Mathlib objects. The sources
contain no `sorry`, and the theorems named below depend only on the axioms
`propext`, `Classical.choice`, and `Quot.sound`.

    lake build SStepMean

This optional target runs 11 Mean expression round trips, compares three
restated theorem types with the release declarations, and checks the formula
in Equation (15). CI builds both targets.

## Model and dependencies

- Floating-point statements use the rounding model of the third-party
  `LeanFpAnalysis` library (repository
  [lean-numerical-stability](https://github.com/AlexGeorgantzas/lean-numerical-stability),
  MIT license, pinned with a Lean 4.35 compatibility patch). Each rounded
  operation satisfies fl(x op y) = (x op y)(1 + delta) with |delta| <= u.
  Overflow and underflow are not modeled.
- One outer iteration of Algorithm 1 is modeled in `LocalModel` by its exact
  and computed quantities (`OuterIteration`) and two predicates. `IsExact` is
  the exact inner loop z = r + alpha G_L d, d = delta(z, y_I),
  x^(s) = x + alpha Y^T d. `IsComputed` collects the requirements under which
  Lemma A.1 is proved: the storage model |Y~ - Y| <= u_A |Y|, the
  kernel-factor requirement Eq. (2) for the rank-local margin GEMV, the
  rank-local Gram matrix GEMM, and the descent-direction GEMV, the AllReduce
  requirement Eq. (5) for the two collectives, a correction requirement,
  Assumption 5.2 for the residual kernel, and the weight update with two
  roundings. The ranks are an arbitrary partition of the features.
- The correction requirement has three coefficients (`CorrectionCoeffs`):
  |z^ - r^ - alpha G^_L d^| <= ar |r^| + alpha (aG + ac j b) |G^_L||d^| in a
  row of inner step j. `CorrectionCoeffs.paper` gives the constants of
  Eq. (8) and Eq. (9), and `CorrectionCoeffs.remark` those of Remark A.2.
- The kernel factors, the collective coefficients, and C_delta are symbolic,
  as in the paper. `KernelInstances`, `CorrectionBound`, and `ResidualKernel`
  show that the rounding model attains the explicit values the paper states.
- Expectations are uniform averages over sample paths of independent uniform
  draws with replacement (`SamplingModel`), the sampling model of
  Algorithm 1, line 1. One draw is a mini-batch of b row indices.

## Local error (Section 5.3, Appendix A.1)

`OuterIteration.mixed_precision_local_error_paper` allows general nonnegative
correction coefficients. To recover Theorem 5.6 as written, choose
`R.corr = CorrectionCoeffs.paper s b uc` with `(s - 1) b uc < 1`.
`KernelParams.ψc_paper` and `LocalBudget.Bc_paper` give the paper's formulas
for `ψc` and `Bc`.

| Lean (module) | Paper | Relation |
|---|---|---|
| `OuterIteration.mixed_precision_local_error_paper` (`MixedPrecisionTheorem`) | Theorem 5.6, Eq. (11), and the bound on \|\|d^ - d\|\|_2 | Exact operator 2-norms (`paperBudget`) and general correction coefficients. The choice above recovers the paper's bound. |
| `OuterIteration.mixed_precision_local_error` (`MixedPrecisionTheorem`) | Theorem 5.6 | The same with any valid bounds in place of the four norms |
| `KernelParams.θr`, `θG`, `θg`, `ψc`; `LocalBudget.Br` ... `ρblock` (`LocalModel`) | Eq. (8), (9), (10), (11) | Same expressions; psi_c and B_c are written in the correction coefficients, and `KernelParams.ψc_paper`, `LocalBudget.Bc_paper` (`CorrectionBound`) show that they equal the displayed ones |
| `OuterIteration.Tr`, `TG`, `Tg`, `Tc` (`LocalModel`) | Source quantities, Eq. (7) | Same quantities |
| `strictBlockLower_neumannSum_inverse` (`LocalTheorem`), `opNorm2Le_opNorm2` (`Norms`) | K_s of Eq. (6) | The finite Neumann sum is the inverse of I - L_sigma alpha \|G_L\|, and K_s is its operator 2-norm |
| `margin_error_abs`, `margin_error_norm` (`KernelBounds`) | Lemma A.1(i), Eq. (16) | Same statement |
| `gram_error_abs`, `gramL_error_abs`, `gram_apply_error_norm`, `gramL_error_opNorm2Le` (`KernelBounds`) | Lemma A.1(ii), Eq. (17) | Same statement |
| `correction_error_abs`, `qcEx_norm_le` (`CorrectionBound`) | Lemma A.1(iii), Eq. (19) | Same statement, for general correction coefficients |
| `correction_abs_le_of_paper_model` (`CorrectionBound`) | Eq. (18): three roundings at u_c | The arithmetic model of the proof implies the correction requirement with the coefficients of Eq. (9) |
| `correction_abs_le_of_remark_model`, `KernelParams.ψc_remark`, `LocalBudget.Bc_remark`, `CorrectionCoeffs.remark_zero` (`CorrectionBound`) | Remark A.2 | Same constants, for the arithmetic model stated in the docstring: converted operands, two roundings at u_c, and an output store |
| `residual_kernel_error_norm_le` (`LocalTheorem`) | Lemma A.1(iv) | Same statement |
| `descent_error_abs` (`KernelBounds`), `descent_error_norm_le` (`LocalTheorem`) | Lemma A.1(v) | Same statement |
| `update_error_norm_le` (`LocalTheorem`) | Lemma A.1(vi) | Same statement |
| `residual_history_recursion`, `strictBlockLower_neumann_resolution_of_le`, `residual_history_error_le` (`LocalTheorem`) | Eq. (20), the step after it, Eq. (21) | Same statements; the vector w uses alpha theta_G H_L \|d\| in place of \|q_G\| |
| `local_error_of_kernel_bounds` (`LocalTheorem`) | Assembly, Eq. (22) | Theorem 5.6 from the conclusions of Lemma A.1(i), (ii), (iii), (v) |
| `LocalBudget.ρblock_sub_firstOrderSum_nonneg` (`FirstOrder`) | Eq. (12): rho_block = sum of the nine rows + a nonnegative remainder | Same statement, for first-order kernel factors bounded by the kernel factors |
| `RmixSecondOrder.rmix_quadratic` (`RmixSecondOrder`) | Quadratic bound on the Eq. (12) remainder | For a fixed block and roundoff direction, the absolute remainder is at most `C t²` for `\|t\| < ε`. Uses the kernel factors of Section 3.2 and `CorrectionCoeffs.paper`. |
| `OuterIteration.uniform_precision_local_error` (`MixedPrecisionTheorem`), `LocalBudget.firstOrderSum_le_grouped` (`FirstOrder`) | Corollary 5.7, Eq. (13), (14) | Same statement; as in the paper, the grouped sum bounds only the first-order part |
| `rectOpNorm2_Y_le_rectOpNorm2_abs_Y`, `OuterIteration.rectOpNorm2_abs_Y_le_sqrt`, `rectOpNorm2_abs_le_frobNormRect`, `frobNormRect_le_sqrt_card_of_row_norm_le`, `rectOpNorm2_le_sqrt_card_of_row_norm_le`, `frobNormRect_gram_le_card`, `frobNormRect_strictBlockLower_gram_le_card` (`Norms`) | Assumption 5.1 and \|\|Y\|\|_2 <= beta_Y <= \|\|Y\|\|_F <= sqrt(sb) | Same statements |
| `matPow_strictBlockLower_eq_zero`, `strictBlockLower`, `master_decomposition_rect` (`Preliminaries`) | Nilpotency, G_L and H_L, 2-norm of Eq. (22) | Steps of the proof |

In `RmixSecondOrder`, `t` scales the roundoffs and the linear collective
coefficients together. The sampled block, exact recurrence, reduction lengths,
and symbolic coefficients such as `C_delta` are fixed. The constants `C` and
`ε` can depend on the block and the direction. `firstOrderSum_scaled` identifies
the linear term with Eq. (12) evaluated at the scaled roundoffs, so the
existing nonnegativity theorem applies under its hypotheses. The general
`rho_expands` theorem takes quadratic expansions of the three kernel factors
as hypotheses.

## Rounding model (Section 3.2, Assumption 5.3, Appendix A.2)

| Lean (module) | Paper | Relation |
|---|---|---|
| `fl_dotProduct_error_gammaQ` (`KernelInstances`) | Eq. (1); phi = gamma_q for a single-format kernel | Same statement for one output entry |
| `convertedKernel_error`, `fl_dotProduct_converted_error`, `kernel_outputStore_error` (`KernelInstances`) | Eq. (3) and the narrower output store | Same factors; c conversions enter through (1 + a)(1 + a') <= (1 + u_16)^c |
| `OuterIteration.marginKernel_of_fl_dotProduct` (`KernelInstances`) | Eq. (2) for the margin GEMV | The kernel requirement of `IsComputed` from sequentially accumulated dot products over each rank's columns. The Gram matrix and descent-direction kernels are not instantiated |
| `ReductionTree.allReduce_error`, `OuterIteration.marginAllReduce_of_reductionTree` (`KernelInstances`) | Assumption 5.3: kappa_AR <= (1 + u_cast)(1 + u)^D - 1 | Same bound, for a binary reduction tree over the ranks |
| `leastSquaresResidual_lipschitz`, `leastSquaresResidual_abs_le` (`Losses`) | Assumption 5.2 for linear regression | Same statements, with one margin bound in the role of max{R, z_max} |
| `logisticResidual_lipschitz_binary`, `logisticResidual_abs_le_one_binary` (`Losses`) | Assumption 5.2 for logistic regression | Same statements |
| `leastSquaresRoundedResidual_error_le` (`Losses`), `leastSquaresConvertedResidual_error_le` (`ResidualKernel`) | Lemma A.3(i) | Same statements, without and with a conversion |
| `logisticKernelResidual_error_le`, `logisticResidual_eq_one_sub_inv` (`ResidualKernel`) | Lemma A.3(ii), Eq. (23) | Same bound, with the additional hypothesis u <= 1/3 (see below); the second lemma identifies the kernel's expression with the residual |
| `logisticStoredKernelResidual_error_le` (`ResidualKernel`) | Lemma A.3(iii) | Same bound, with u <= 1/3 |
| `leastSquaresConvertedResidual_error_le_Ddelta`, `logisticKernelResidual_error_le_Ddelta`, `logisticStoredKernelResidual_error_le_Ddelta` (`ResidualKernel`) | The values of C_delta in Lemma A.3 | The bounds in the form C_delta u_sigma D_delta of Assumption 5.2 |

Lemma A.3 is stated in the paper for an IEEE format. Its proof uses
pi^ <= (1 + u)/(1 - u) < 2, which holds for u < 1/3 and therefore for every
IEEE format. The rounding model of the formalization does not restrict u in
this way, and for u = 1/2 the bound Eq. (23) does not follow from it, so the
formal statements carry the hypothesis u <= 1/3.

## Convergence (Section 5.4, Appendix A.4)

The GLM convergence theorems with suffix `_of_smooth` accept a proof of
`FirstOrderSmooth F gradF LF`. The objective smoothness constant `L_F`
sets the step-size limit `1 / L_F` and the final-loss factor `L_F / 2`.
The residual Lipschitz constant `L_sigma` enters the local budget of
Theorem 5.6. `firstOrderSmooth_of_lipschitz_gradient` derives the smoothness
hypothesis from an `L_F`-Lipschitz gradient. `glm_firstOrderSmooth` can use
an operator norm bound `c` on the feature matrix to give `L_F = L_sigma c²/m`.
The two specializations without the suffix derive smoothness from
Assumptions 5.1 and 5.2 using `L_F = L_sigma`.

| Lean (module) | Paper | Relation |
|---|---|---|
| `casgd_glm_finite_horizon_mixed_precision_of_smooth` (`GLMConvergence`) | Theorem 5.8 with rho bounding rho_block of Theorem 5.6 | GLM theorem with objective smoothness L_F and local residual Lipschitz constant L_sigma |
| `casgd_glm_finite_horizon_of_block_error_of_smooth` (`GLMConvergence`) | Theorem 5.8 | The same with the per-block error bound \|\|x^(s) computed - x^(s) exact\|\|_2 <= rho as a hypothesis |
| `casgd_paper_global_finite_horizon_uniform_sampling` (`SamplingModel`) | Theorem 5.8 | Same conclusions for an abstract objective and stochastic gradient with constant L_F; first-order conditions and single-draw moment conditions are hypotheses |
| `glmGradient_lipschitz_of_row_norm_le`, `glm_firstOrderSmooth_of_row_norm_le` (`GLMSmoothness`) | L_F <= L_sigma from Assumptions 5.1 and 5.2 (Appendix A.4) | Same statement |
| `firstOrderSmooth_of_lipschitz_gradient`, `descent_of_lipschitz_deriv` (`GLMSmoothness`) | Smoothness inequality used in Appendix A.4 | Derived from a Lipschitz gradient |
| `firstOrderStronglyConvexOn_of_strongly_convex` (`GLMSmoothness`) | Strong convexity inequality used in Appendix A.4 | Derived from the definition of strong convexity on X_R |
| `exists_mem_ball_ne_of_norm_lt` (`GLMSmoothness`) | x* in the interior of X_R | Gives the second point of X_R that the abstract theorem needs |
| `glmBatchGradient_unbiased`, `glmBatchGradient_variance`, `glmBatchGradient_variance_le` (`MiniBatch`) | Unbiasedness and the variance bound sigma_F^2 / b of Assumption 5.5 | Derived for b independent uniform row indices; the variance is exactly the per-sample variance divided by b |
| `glmSampleVariance_le_sq_of_bounded_residual` (`MiniBatch`) | "bounded variance on the stated region" | sigma_F^2 = D_delta^2 is admissible under Assumptions 5.1 and 5.2 |
| `IsExact.margin_eq_xin`, `IsExact.xin_succ`, `stochasticBlockState_glmBatchGradient_eq_xs` (`MiniBatch`) | "The exact CA-SGD block is the composition of s mini-batch SGD steps", eta = b alpha | Derived from the exact inner loop of Appendix A.1 |
| `OuterIteration.exists_isExact` (`MiniBatch`) | Existence of the exact inner loop | Derived |
| `inner_grad_ge_of_strongly_convex`, `grad_sq_le_of_smooth`, `gradient_step_contract_of_optimization_model`, `loss_gap_le_of_smooth` (`OptimizationModel`) | One-step inequalities and the final-loss bound of Appendix A.4 | Same inequalities |
| `samplePathConditionalExpectation_adapted_draw` (`SamplingModel`) | Fresh samples independent of the previous iterates | Conditional expectation of a function of the current iterate and the next draw is the average over that draw |
| `paperGlobalDistanceBound`, `paperVarianceNeighborhood` (`OptimizationModel`) | Right-hand side of Eq. (15), nu_s | Same expressions |
| `expected_block_contraction_of_conditional_step_vec_upto` (`SamplingModel`), `young_sq_vec`, `global_convergence_upto` (`OptimizationModel`) | Eq. (24), Young's inequality, unrolling to Eq. (15) | Steps of the proof |

Hypotheses of `casgd_glm_finite_horizon_mixed_precision_of_smooth`:

- Data and loss. The loss l(r, y) is differentiable in the margin with
  derivative -delta(r, y), and
  delta is L_sigma-Lipschitz in the margin for every label of the data set
  (Assumption 5.2). For logistic regression with labels in {-1, +1},
  `logisticResidual_lipschitz_binary` gives L_sigma = 1/4.
- Objective. F is mu_F-strongly convex on X_R = {x : ||x||_2 <= R}, in the
  standard form F(x + t(y - x)) <= (1 - t) F(x) + t F(y) - (mu_F / 2) t (1 - t)
  ||y - x||^2. F satisfies the global first-order upper bound with constant
  L_F. x* minimizes F over R^n and ||x*||_2 < R. There is at least one feature.
- Variance. The per-sample gradient variance is at most sigma_F^2 on X_R.
- Step size. L_F > 0 and 0 < eta <= 1 / L_F.
- Sampling. T >= M s independent uniform mini-batches of b row indices; inner
  step t of block h uses draw h s + t. The initial iterate is deterministic,
  and the iterate x^_h depends only on the draws of blocks 0 to h - 1.
- Bounded iterates (Assumption 5.4). The exact inner iterates lie in X_R for
  every sample path.
- Computed iteration. For every block and sample path there is an outer
  iteration on the sampled rows that starts at x^_h and ends at x^_{h+1},
  satisfies `IsExact` and `IsComputed`, has |z^| <= z_max, tau < 1, and
  rho_block <= rho.
- chi > 0 with (1 + chi)(1 - mu_F eta)^s < 1, as in Theorem 5.8.

Bounds that the paper assumes almost surely are required for every sample
path; on the finite model every sample path has positive probability.

## What remains a hypothesis

- The conditions of the paper's theorems: bounded iterates, tau < 1,
  |z^| <= z_max, strong convexity on X_R, a minimizer in the interior of X_R,
  and a variance bound. The package does not establish them for a data set or
  a recipe.
- For the convergence theorem: one rho with rho_block <= rho on every block
  and sample path, a deterministic initial iterate, and iterates x^_h that
  depend only on the draws of blocks 0 to h - 1.
- Sign and size conditions: the coefficients of `KernelParams` are
  nonnegative (`KernelParams.Nonneg`), alpha >= 0, s >= 1, and b >= 1.
- That an implementation satisfies the requirements of `IsComputed`. Under
  the rounding model the package derives the margin kernel and margin
  AllReduce requirements (sequentially accumulated dot products, a reduction
  tree), the correction requirement row by row from the arithmetic of
  Eq. (18), and the residual bounds of Lemma A.3. The Gram matrix and
  descent-direction kernel requirements and the two-rounding weight update
  are not derived. The package does not model a GPU library, an MPI or NCCL
  collective, or the device exponential, and phi_exp of Lemma A.3 is
  symbolic.
- The values of the rounding-model parameters for a format (for example
  u_BF16 = 2^-8) and the reduction-length conditions n_loc u < 1, s b u < 1,
  (s - 1) b u_c < 1, which appear as hypotheses where they are used.
