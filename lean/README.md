# Lean 4 formalization

This directory contains Lean 4 proofs of components of the analysis in
Section 5 and Appendix A of the paper. Numbers below refer to the paper.

The package is not a formal proof of the paper's results. It proves the
convergence bound of Theorem 5.8 from hypotheses that are assumed directly
and not derived from Assumptions 5.1 to 5.5, one of which is stronger than
what the paper's proof uses, and individual steps of the proof of the local
error bound of Theorem 5.6. The tables state, for each formal statement, how it
relates to the statement in the paper.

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
| `casgd_paper_global_finite_horizon` (`GlobalTheorem`) | Theorem 5.8: Eq. (15) and the final-loss bound | Same conclusions under different hypotheses; see below |
| `casgd_paper_global_finite_horizon_sample_paths` (`FiniteProbability`) | Theorem 5.8 | The same statement with the expectation taken over uniform draws with replacement; the hypotheses on the iteration are unchanged |
| `samplePathIsExpectation`, `samplePathIsConditionalExpectation` (`FiniteProbability`) | Sampling model of Algorithm 1, line 1 | Instance of the two expectation interfaces |
| `paperGlobalDistanceBound` (`GlobalTheorem`) | Right-hand side of Eq. (15) | Same expression |
| `paperVarianceNeighborhood` (`GlobalTheorem`), `paper_nu_s_eq_geometric_variance` (`Assembly`) | nu_s of Theorem 5.8 | Same quantity; closed form proved |
| `expected_block_contraction_of_conditional_step_vec_upto` (`GlobalTheorem`) and its variants in `Assembly` | Exact block contraction, Eq. (24) | Unconditional expectation and generic constants; the one-step contraction is a hypothesis |
| `expected_sgd_step_contraction_from_moments`, `conditional_sgd_step_contraction_*` (`Assembly`) | One-step contraction with factor 1 - mu_F eta | Same inequality, from the first-order hypotheses described below |
| `young_sq_vec` (`Assembly`) | Young's inequality with parameter chi | Step of the proof |
| `global_convergence`, `perturbed_geom_recursion` (`GlobalConvergence`) | Unrolling of the recursion to Eq. (15) | Scalar recursion; the one-block inequality is a hypothesis |
| `expected_loss_gap_le_of_sqdist` (`Assembly`) | Final-loss bound | The inequality F(x) - F(x*) <= (L_F / 2) ||x - x*||^2 is a hypothesis |

Hypotheses of `casgd_paper_global_finite_horizon` that differ from those of
Theorem 5.8:

- Strong convexity, smoothness, and eta <= 1/L_F are replaced by two
  inequalities at the visited iterates, with g the gradient of F at x:
  (a) mu_F ||x - x*||^2 <= <g, x - x*> and (b) eta ||g||^2 <= <g, x - x*>.
  Neither is derived in Lean. (a) follows from strong convexity on X_R.
  (b) is stronger than what the proof in Appendix A.4 uses, which needs only
  a combination of the two. (b) follows from Assumption 5.5 when
  eta <= 1/(2 L_F); for eta up to 1/L_F it follows when F is convex on all
  of R^n, which holds for linear and logistic regression but is not part of
  Assumption 5.5.
- Unbiasedness and the variance bound sigma_F^2 / b are hypotheses on
  conditional expectations.
- Each inner step is required to agree with a mini-batch SGD step in the
  conditional expectation of the squared distance to the minimizer.
- The perturbation bound ||e_h||_2 <= rho is assumed for every outcome,
  where the paper assumes it almost surely. In the paper, rho bounds the
  local radius of Theorem 5.6, which is not formalized here.
- The initial iterate is deterministic.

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
- The derivation of the hypotheses of the convergence theorem from
  Assumptions 5.1 to 5.5.
