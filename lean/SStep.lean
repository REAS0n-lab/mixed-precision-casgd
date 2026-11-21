import SStep.CASGD.PerSourceBounds
import SStep.CASGD.CombinedSourceBounds
import SStep.CASGD.BlockStructure
import SStep.CASGD.Nilpotent
import SStep.CASGD.LocalError
import SStep.CASGD.GlobalConvergence
import SStep.CASGD.Assembly
import SStep.CASGD.GlobalTheorem
import SStep.CASGD.FiniteProbability
import SStep.CASGD.OptimizationModel
import SStep.CASGD.SamplingModel
import SStep.CASGD.Losses
import SStep.CASGD.RowNorm

/-!
# Formalized components of the mixed-precision CA-SGD error analysis

Lean 4 proofs accompanying the paper *Mixed-Precision Communication-Avoiding
SGD for Generalized Linear Models on GPUs* (ACM Transactions on Mathematical
Software). Theorem, assumption, lemma, remark, section, and equation numbers in
the docstrings of this package refer to that paper.

## Scope

* Convergence (Section 5.4). `casgd_paper_global_finite_horizon_uniform_sampling`
  proves the expected-distance bound Eq. (15) and the final-loss bound of
  Theorem 5.8 for mini-batch SGD on independent uniform draws with
  replacement. Its hypotheses are the conditions of Assumption 5.5 in
  first-order form, unbiasedness and the variance bound for a single draw,
  `η ≤ 1/L_F`, Assumption 5.4 for the exact inner iterates, and the per-block
  perturbation bound `‖e_h‖₂ ≤ ρ`. `casgd_paper_global_finite_horizon` is the
  underlying statement over an abstract expectation interface, with the
  consequences of Assumption 5.5 as hypotheses.
* Local error (Section 5.3, Appendix A.1). The package proves components of the
  proof of Theorem 5.6: rounding and storage bounds for the margin and the Gram
  matrix, the residual bound of Lemma A.1(iv), the strict block lower
  triangular structure, its nilpotency and the finite Neumann sum behind `K_s`
  (Eq. (6)), and the 2-norm of the error decomposition Eq. (22).
* Losses (Assumption 5.2, Appendix A.2). Lipschitz constants and bounds for the
  residuals of linear and logistic regression, and the rounding bound of
  Lemma A.3(i).

Not formalized: Theorem 5.6 itself, Corollary 5.7, Lemma A.1(iii), (v), and
(vi), Remark A.2, and Lemma A.3(ii) and (iii).

## Arithmetic model

Floating-point statements use `FPModel` of the `LeanFpAnalysis` library: each
rounded operation satisfies `fl(x op y) = (x op y)(1 + δ)` with `|δ| ≤ u`, and
overflow and underflow are not modeled. The AllReduce bound of Assumption 5.3
enters as a hypothesis, as in the paper.

## Modules

* `PerSourceBounds`: 2-norm rounding bounds for a GEMV and for a GEMM applied
  to a vector, with the factor `γ_n` of Eq. (1).
* `CombinedSourceBounds`: margin and Gram matrix error bounds that combine
  kernel rounding, feature storage, and an AllReduce hypothesis; the residual
  bound of Lemma A.1(iv).
* `BlockStructure`: the strict block lower triangular part of a matrix and the
  entrywise-majorant bounds behind `T_G` of Eq. (7).
* `Nilpotent`: nilpotency of the strict block lower triangular part and the
  resolution by the finite Neumann sum.
* `LocalError`: amplification by a bound `K_s` on the Neumann sum (Eq. (6)) and
  the 2-norm of the error decomposition Eq. (22).
* `GlobalConvergence`: the expectation interface and the scalar perturbed
  geometric recursion behind Eq. (15).
* `Assembly`: a Frobenius bound on `K_s`, Young's inequality, the one-step and
  block contractions of mini-batch SGD, and the expected-distance recursion.
* `GlobalTheorem`: the convergence bound of Theorem 5.8.
* `FiniteProbability`: an instance of the expectation interfaces for uniform
  draws with replacement, and the convergence bound stated for it.
* `OptimizationModel`: the convergence bound of Theorem 5.8 from strong
  convexity on `X_R`, smoothness, and `η ≤ 1/L_F` (Assumption 5.5).
* `SamplingModel`: the convergence bound of Theorem 5.8 for mini-batch SGD on
  uniform draws with replacement, with the conditions on conditional
  expectations derived from conditions on a single draw.
* `Losses`: the constants of Assumption 5.2 for linear and logistic regression
  and the residual rounding bound of Lemma A.3(i).
* `RowNorm`: the bounds `‖Y‖₂ ≤ √(sb)` and `‖Yᵀ‖₂ ≤ √(sb)` of Assumption 5.1
  and a dot product with BF16 operands and FP32 accumulation (Eq. (3)).
-/
