import SStep.CASGD.Preliminaries
import SStep.CASGD.LocalModel
import SStep.CASGD.Norms
import SStep.CASGD.KernelBounds
import SStep.CASGD.CorrectionBound
import SStep.CASGD.LocalTheorem
import SStep.CASGD.FirstOrder
import SStep.CASGD.RmixSecondOrder
import SStep.CASGD.MixedPrecisionTheorem
import SStep.CASGD.KernelInstances
import SStep.CASGD.Losses
import SStep.CASGD.ResidualKernel
import SStep.CASGD.OptimizationModel
import SStep.CASGD.SamplingModel
import SStep.CASGD.GLMSmoothness
import SStep.CASGD.MiniBatch
import SStep.CASGD.GLMConvergence

/-!
# Formalization of the mixed-precision CA-SGD error analysis

Lean 4 proofs accompanying the paper *Mixed-Precision Communication-Avoiding
SGD for Generalized Linear Models on GPUs* (ACM Transactions on Mathematical
Software). Theorem, assumption, lemma, remark, section, and equation numbers in
the docstrings of this package refer to that paper.

## Scope

* Local error (Section 5.3, Appendix A.1).
  `OuterIteration.mixed_precision_local_error_paper` is Theorem 5.6 for the
  model of one outer iteration in `LocalModel`: the hypotheses are the storage
  model, the kernel-factor requirement Eq. (2), the AllReduce requirement
  Eq. (5), the correction requirement, Assumption 5.2, the two-rounding weight
  update, `|ẑ| ≤ z_max`, and `τ < 1`; the conclusion is Eq. (11) with the
  constants of Eq. (8) to Eq. (10). Lemma A.1(i) to (vi) and Remark A.2 are
  proved on the way. `LocalBudget.ρblock_sub_firstOrderSum_nonneg` gives the
  sign of the Eq. (12) remainder. `RmixSecondOrder.rmix_quadratic` bounds its
  magnitude by `C t²` locally along a fixed roundoff direction, using the
  explicit kernel factors of Section 3.2 and the main correction model.
  `OuterIteration.uniform_precision_local_error` is Corollary 5.7.
* Rounding model (Section 3.2, Assumption 5.3, Appendix A.2). `KernelInstances`
  shows that the kernel factors of Eq. (1) and Eq. (3) and the explicit
  AllReduce coefficient of Assumption 5.3 are attained under the rounding
  model; `ResidualKernel` proves Lemma A.3.
* Convergence (Section 5.4, Appendix A.4).
  `casgd_glm_finite_horizon_mixed_precision_of_smooth` is Theorem 5.8 for the
  GLM objective with mini-batches of independent uniform row indices. It uses
  the objective smoothness bound `L_F` for the step size and final loss and
  takes the per-block radius `ρ` from Theorem 5.6 with `L_σ` in its local
  budget. The first-order form of strong convexity, unbiasedness and the
  variance bound `σ_F²/b`, and the identification of the exact CA-SGD block
  with `s` SGD steps are derived. `casgd_glm_finite_horizon_mixed_precision`
  derives an objective smoothness bound by taking `L_F = L_σ`.
  `casgd_paper_global_finite_horizon_uniform_sampling`
  is the underlying statement for an abstract objective and stochastic
  gradient.

## What remains a hypothesis

The theorems are conditional in the same way as the paper's: bounded iterates
(Assumption 5.4), `τ < 1`, `|ẑ| ≤ z_max`, strong convexity of `F` on `X_R`, the
existence of a minimizer in the interior of `X_R`, a bound on the per-sample
gradient variance, a single `ρ` that bounds `ρ_block` on every block, a
deterministic initial iterate, and iterates that depend only on the draws of
earlier blocks are hypotheses. The kernel factors, collective
coefficients, and the residual coefficient `C_δ` are symbolic, as in the paper;
the package shows that the rounding model attains the explicit values for the
margin kernel, the margin AllReduce, the correction, and the residual, not
that a GPU library satisfies the rounding model. Lemma A.3(ii) and (iii) carry the
hypothesis `u ≤ 1/3`, which every IEEE format satisfies and the rounding model
does not imply.

## Arithmetic model

Floating-point statements use `FPModel` of the `LeanFpAnalysis` library: each
rounded operation satisfies `fl(x op y) = (x op y)(1 + δ)` with `|δ| ≤ u`, and
overflow and underflow are not modeled.

## Modules

Local error:

* `LocalModel`: definitions. The constants of Eq. (8) to Eq. (11), the source
  quantities of Eq. (7), the model of one outer iteration, and the GLM
  objective and gradients.
* `Preliminaries`: elementary 2-norm bounds, `‖Y‖₂ ≤ √(sb)` under
  Assumption 5.1, the strict block lower triangular part and its nilpotency,
  and the 2-norm of the error decomposition Eq. (22).
* `Norms`: the operator 2-norm as a least constant, and the consequences of
  Assumption 5.1.
* `KernelBounds`: Lemma A.1(i), (ii), (v).
* `CorrectionBound`: Lemma A.1(iii) and Remark A.2.
* `LocalTheorem`: Lemma A.1(iv), (vi), the recursion Eq. (20), the bound
  Eq. (21), and the assembly Eq. (22).
* `MixedPrecisionTheorem`: Theorem 5.6 and Corollary 5.7.
* `FirstOrder`: the first-order expansion Eq. (12) and the grouping Eq. (13).
* `RmixSecondOrder`: the quadratic bound on the remainder of Eq. (12).
* `KernelInstances`: Eq. (1), Eq. (3), and the explicit bound of
  Assumption 5.3.
* `Losses`, `ResidualKernel`: the constants of Assumption 5.2 for linear and
  logistic regression, and Lemma A.3.

Convergence:

* `OptimizationModel`: the first-order forms of strong convexity and
  smoothness, the one-step inequalities of Appendix A.4, and the quantities of
  Eq. (15).
* `SamplingModel`: uniform draws with replacement and Theorem 5.8 on that
  model for an abstract objective.
* `GLMSmoothness`: smoothness of the GLM objective with `L_F ≤ L_σ`, the
  descent lemma, and strong convexity in first-order form.
* `MiniBatch`: unbiasedness and variance of the mini-batch gradient, and the
  exact CA-SGD block as `s` SGD steps.
* `GLMConvergence`: Theorem 5.8 for the GLM objective, with `ρ` from
  Theorem 5.6.
-/
