# Lean 4 formalization

This directory contains Lean 4 proofs of components of the analysis in
Section 5 and Appendix A of the paper. Numbers below refer to the paper.

The package is not a formal proof of the paper's results. It proves the
convergence bound of Theorem 5.8 for mini-batch SGD on independent uniform
draws, from Assumptions 5.4 and 5.5 in the form stated below and with the
per-block error bound as a hypothesis, and it proves individual steps of the
proof of the local error bound of Theorem 5.6. The tables state, for each
formal statement, how it relates to the statement in the paper.

## Build

    lake exe cache get
    lake build

The toolchain is fixed by `lean-toolchain` and the dependencies by
`lake-manifest.json`. `lake exe cache get` downloads prebuilt Mathlib
objects. The sources contain no `sorry`, and the theorems named below depend
only on the axioms `propext`, `Classical.choice`, and `Quot.sound`.

## Model and dependencies

- Floating-point statements use the rounding model of the third-party
  `LeanFpAnalysis` library (repository
  [lean-numerical-stability](https://github.com/AlexGeorgantzas/lean-numerical-stability),
  MIT license, required at a fixed commit and used unmodified). Each rounded
  operation satisfies fl(x op y) = (x op y)(1 + delta) with |delta| <= u.
  Overflow and underflow are not modeled.
- Matrix-vector and matrix-matrix products are the sequentially accumulated
  kernels of that library in one format. Mixed-format kernels, the kernel
  factors of Eq. (2) for GPU libraries, and the conversion counts of Eq. (3)
  are not modeled, apart from the dot product in `RowNorm`.
- The AllReduce bound of Assumption 5.3 enters as a hypothesis, as in the
  paper.
- Expectations are taken through two abstract interfaces, `IsExpectation` and
  `IsConditionalExpectation`. `FiniteProbability` constructs an instance of
  both for independent uniform draws with replacement from a finite set, the
  sampling model of Algorithm 1, line 1.

## Convergence (Section 5.4, Appendix A.4)

| Lean (module) | Paper | Relation |
|---|---|---|
| `casgd_paper_global_finite_horizon_uniform_sampling` (`SamplingModel`) | Theorem 5.8: Eq. (15) and the final-loss bound | Same conclusions for mini-batch SGD on uniform draws with replacement, from the hypotheses listed below |
| `casgd_paper_global_finite_horizon_of_optimization_model` (`OptimizationModel`) | Theorem 5.8 | Same conclusions over the abstract expectation interfaces; the objective satisfies Assumption 5.5 in first-order form, and the conditions on the stochastic gradient are hypotheses on conditional expectations |
| `casgd_paper_global_finite_horizon` (`GlobalTheorem`) | Theorem 5.8 | Same conclusions; the consequences of Assumption 5.5 used in the proof are hypotheses (see the end of this section) |
| `casgd_paper_global_finite_horizon_sample_paths` (`FiniteProbability`) | Theorem 5.8 | The previous statement with the expectation taken over uniform draws with replacement |
| `inner_grad_ge_of_strongly_convex`, `grad_sq_le_of_smooth`, `gradient_step_sq_dist_le_of_optimization_model`, `gradient_step_contract_of_optimization_model` (`OptimizationModel`) | One-step inequalities of Appendix A.4 | Same inequalities, including the term -2 eta (1 - eta L_F)(F(x) - F(x*)) that eta <= 1/L_F makes nonpositive |
| `loss_gap_le_of_smooth`, `grad_eq_zero_of_smooth_of_minimizer` (`OptimizationModel`) | F(x) - F(x*) <= (L_F / 2) \|\|x - x*\|\|^2 and grad F(x*) = 0 | Derived from smoothness and minimality of x* |
| `samplePathConditionalExpectation_adapted_draw` (`SamplingModel`) | Fresh samples independent of the previous iterates | Conditional expectation of a function of the current iterate and the next draw is the average over that draw |
| `samplePathIsExpectation`, `samplePathIsConditionalExpectation` (`FiniteProbability`) | Sampling model of Algorithm 1, line 1 | Instance of the two expectation interfaces |
| `paperGlobalDistanceBound` (`GlobalTheorem`) | Right-hand side of Eq. (15) | Same expression |
| `paperVarianceNeighborhood` (`GlobalTheorem`), `paper_nu_s_eq_geometric_variance` (`Assembly`) | nu_s of Theorem 5.8 | Same quantity; closed form proved |
| `expected_block_contraction_of_conditional_step_vec_upto` (`GlobalTheorem`) and its variants in `Assembly` | Exact block contraction, Eq. (24) | Unconditional expectation and generic constants; the one-step contraction is a hypothesis |
| `expected_sgd_step_contraction_from_moments`, `conditional_sgd_step_contraction_*` (`Assembly`) | One-step contraction with factor 1 - mu_F eta | Same inequality, from the two gradient inequalities described at the end of this section; `expected_sgd_step_contraction_of_optimization_model` (`OptimizationModel`) proves it from Assumption 5.5 |
| `young_sq_vec` (`Assembly`) | Young's inequality with parameter chi | Step of the proof |
| `global_convergence`, `perturbed_geom_recursion` (`GlobalConvergence`) | Unrolling of the recursion to Eq. (15) | Scalar recursion; the one-block inequality is a hypothesis |
| `expected_loss_gap_le_of_sqdist` (`Assembly`) | Final-loss bound | The inequality F(x) - F(x*) <= (L_F / 2) \|\|x - x*\|\|^2 is a hypothesis of this lemma |

Hypotheses of `casgd_paper_global_finite_horizon_uniform_sampling`, next to
the assumptions of Theorem 5.8:

- Sampling. A sample path is T >= M s independent uniform draws with
  replacement from a finite set; one draw is one mini-batch, and inner step t
  of outer iteration h uses draw h s + t. The expectation is the average over
  all sample paths. This is the sampling model of Assumption 5.5 and
  Algorithm 1, line 1.
- Objective. Strong convexity on X_R and smoothness are stated in first-order
  form for a function F and a map gradF: F(y) >= F(x) + <gradF(x), y - x> +
  (mu_F / 2) ||y - x||^2 for x, y in X_R, and F(y) <= F(x) + <gradF(x), y - x>
  + (L_F / 2) ||y - x||^2 for all x, y. The map gradF is not required to be
  the derivative of F, the second inequality is not derived from a Lipschitz
  gradient, and L_F <= L_sigma is not derived from Assumptions 5.1 and 5.2.
  F is an arbitrary function, not the finite sum of Section 2.
- Minimizer. x* minimizes F over R^n and lies in X_R, and X_R contains a
  second point. grad F(x*) = 0 is derived. The second point replaces "x* in
  the interior of X_R"; it gives mu_F <= L_F, without which the right-hand
  side of Eq. (15) can be negative.
- Stochastic gradient. For x in X_R, the average of the mini-batch gradient
  over one uniform draw equals gradF(x), and the average squared deviation is
  at most sigma_F^2 / b. These are hypotheses on one draw. They are not
  derived from the rows of a mini-batch, and b enters only through this
  bound.
- Step size. 0 < eta <= 1 / L_F, as in Assumption 5.5.
- Bounded iterates (Assumption 5.4). The exact inner iterates at which a
  gradient is evaluated lie in X_R, for every sample path.
- Perturbation. ||e_h||_2 <= rho for every sample path, and e_h depends only
  on the draws of outer iterations 0 to h (not required for the last outer
  iteration). On this finite model every sample path has positive
  probability, so "for every sample path" and "almost surely" coincide. In
  the paper rho bounds the local radius of Theorem 5.6, which is not
  formalized here; rho is a free constant in the formal statement.
- The initial iterate is deterministic, and chi > 0 with
  (1 + chi)(1 - mu_F eta)^s < 1, as in Theorem 5.8.

`casgd_paper_global_finite_horizon` (`GlobalTheorem`) is the statement these
results build on. In place of the conditions on the objective it assumes two
inequalities at the visited iterates, with g the gradient of F at x:
(a) mu_F ||x - x*||^2 <= <g, x - x*> and (b) eta ||g||^2 <= <g, x - x*>.
(b) is stronger than what the proof in Appendix A.4 uses: the two inequalities
of that proof give (b) only for eta <= 1 / (2 L_F). `OptimizationModel`
therefore follows Appendix A.4 and does not use (b).

## Local error (Section 5.3, Appendix A.1)

| Lean (module) | Paper | Relation |
|---|---|---|
| `matVec_error_bound_vecNorm2` (`PerSourceBounds`) | Eq. (2) with the factor gamma_n of Eq. (1) | Kernel term of the margin and descent-direction bounds, in the 2-norm, one format |
| `matMul_apply_error_bound_vecNorm2` (`PerSourceBounds`) | Eq. (2) for the Gram matrix product | Kernel term applied to a vector; full product, not its strict block lower part |
| `storage_apply_error_vecNorm2`, `gram_storage_apply_error_vecNorm2` (`CombinedSourceBounds`) | Storage steps in the proofs of Lemma A.1(i) and (ii) | Steps of the proofs |
| `margin_source_bound` (`CombinedSourceBounds`) | Lemma A.1(i), Eq. (16) | Differs: one product over all columns in place of rank-local blocks, and an AllReduce hypothesis relative to \|Y\|\|x\| in place of Eq. (5). The first-order coefficient agrees with theta_r of Eq. (8); higher-order terms differ |
| `gram_source_bound` (`CombinedSourceBounds`) | Lemma A.1(ii) | Differs: full Gram matrix applied to d, without the strict block lower restriction or the factor alpha; the kernel bound is a hypothesis. The first-order coefficient agrees with theta_G of Eq. (8) |
| `residual_source_bound` (`CombinedSourceBounds`) | Lemma A.1(iv) | Same statement; the componentwise bound of Assumption 5.2 is a hypothesis, as in the paper |
| `strictBlockLower`, `strictBlockLower_abs_le_mask`, `strictBlockLower_apply_bound_scaled` (`BlockStructure`) | G_L, H_L, and the bound by T_G of Eq. (7) | Definition and steps of the proof |
| `matPow_strictBlockLower_eq_zero` (`Nilpotent`) | Nilpotency behind the finite sum in Eq. (6) | Same statement |
| `strictBlockLower_neumann_resolution` (`Nilpotent`) | Step after Eq. (20) | Differs: assumes the linear system (I - L) w = v, where the paper starts from a componentwise inequality |
| `strictBlockLower_neumann_resolution_norm` (`LocalError`) | K_s of Eq. (6) | K_s is any bound on the 2-norm of the Neumann sum |
| `neumann_opNorm2Le_frob` (`Assembly`) | K_s of Eq. (6) | Uses the Frobenius norm of the Neumann sum, an upper bound on K_s |
| `master_decomposition_bound`, `master_decomposition_rect` (`LocalError`) | Eq. (22) in the 2-norm | The identity Eq. (22) is a hypothesis |
| `rectOpNorm2Le_sqrt_card_of_row_norm_le`, `rectOpNorm2Le_transpose_sqrt_of_row_norm_le` (`RowNorm`) | \|\|Y\|\|_2 <= sqrt(sb) under Assumption 5.1 | Same statement |
| `bf16_fp32_dotProduct_error` (`RowNorm`) | Eq. (3) | One dot product with both operands converted (c = 2); the bound has a different form and is not shown to equal the factor of Eq. (3) |

## Losses (Assumption 5.2, Appendix A.2)

| Lean (module `Losses`) | Paper | Relation |
|---|---|---|
| `leastSquaresResidual_lipschitz` | Assumption 5.2, L_sigma = 1 | Same statement |
| `leastSquaresResidual_abs_le` | Assumption 5.2, D_delta for linear regression | Same, with one margin bound in the role of max{R, z_max} |
| `leastSquaresRoundedResidual_error_le` | Lemma A.3(i), C_delta = 1 | Same statement for operands used without conversion; the case with a conversion is not formalized |
| `logisticResidual_lipschitz_binary` | Assumption 5.2, L_sigma = 1/4 | Same statement |
| `logisticResidual_abs_le_one_binary` | Assumption 5.2, D_delta = 1 | Same statement |
| `logisticRoundedResidual_error_le` | Lemma A.3(ii), Eq. (23) | Different kernel: the sigmoid is exact and only the multiplications and the subtraction round. The paper's kernel has a rounded exponential and a rounded division |

## Not formalized

- Theorem 5.6 (the mixed-precision local error bound), its first-order
  expansion Eq. (12), and Corollary 5.7.
- Lemma A.1(iii) (correction), (v) (descent direction), and (vi) (weight
  update), and Remark A.2.
- Lemma A.3(ii) for the kernel of Eq. (23), and Lemma A.3(iii).
- For the convergence theorem: the bound L_F <= L_sigma from Assumptions 5.1
  and 5.2, the first-order smoothness inequality from a Lipschitz gradient,
  unbiasedness and the variance bound of a mini-batch gradient from the rows
  it averages, and the link between rho and Theorem 5.6.
