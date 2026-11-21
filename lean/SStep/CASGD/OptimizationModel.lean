-- SStep/CASGD/OptimizationModel.lean

import SStep.CASGD.GlobalTheorem

/-!
# The optimization model of Assumption 5.5 and the hypotheses of Theorem 5.8

`casgd_paper_global_finite_horizon` (module `GlobalTheorem`) assumes two
first-order inequalities at the visited iterates (`hstrong`, `hsmooth`) and the
final-loss inequality (`hloss`). This module replaces them by the conditions of
Assumption 5.5 on the objective, stated in first-order form for a function
`F`, a map `gradF`, a set `X` (the region `X_R`), and a point `xstar`:

* `FirstOrderStronglyConvexOn F gradF X μ` (SC): for `x, y ∈ X`,
  `F(y) ≥ F(x) + ⟨gradF(x), y - x⟩ + (μ/2) ‖y - x‖₂²`;
* `FirstOrderSmooth F gradF L` (SM): for all `x, y`,
  `F(y) ≤ F(x) + ⟨gradF(x), y - x⟩ + (L/2) ‖y - x‖₂²`;
* (MIN): `F(xstar) ≤ F(y)` for all `y`, and `xstar ∈ X`.

The proof follows Appendix A.4. It does not pass through `hsmooth`, which the
two inequalities of that proof yield only for `η ≤ 1/(2 L_F)`.

## Main results

* `inner_grad_ge_of_strongly_convex`:
  `⟨gradF(x), x - x⋆⟩ ≥ F(x) - F(x⋆) + (μ/2) ‖x - x⋆‖₂²` for `x ∈ X`.
* `grad_sq_le_of_smooth`: `‖gradF(x)‖₂² ≤ 2 L (F(x) - F(x⋆))` for all `x`.
* `grad_eq_zero_of_smooth_of_minimizer`: `gradF(x⋆) = 0`, a consequence of SM
  and MIN.
* `gradient_step_cross_terms_le_of_optimization_model`,
  `gradient_step_sq_dist_le_of_optimization_model`,
  `gradient_step_contract_of_optimization_model`: the one-step inequalities of
  Appendix A.4 for an exact gradient step, the last one for `η ≤ 1/L`.
* `loss_gap_le_of_smooth`: `F(y) - F(x⋆) ≤ (L/2) ‖y - x⋆‖₂²`.
* `strong_monotone_of_strongly_convex`: `μ ‖x - x⋆‖₂² ≤ ⟨gradF(x), x - x⋆⟩`
  for `x ∈ X`, the hypothesis `hstrong` of
  `casgd_paper_global_finite_horizon`.
* `strong_convexity_le_smoothness`: `μ ≤ L` when `X` contains a point other
  than `x⋆`.
* `expected_sgd_step_contraction_of_optimization_model` and its conditional
  forms: the one-step contraction of mini-batch SGD with factor `1 - μ η` for
  `η ≤ 1/L`.
* `casgd_paper_global_finite_horizon_of_optimization_model`: the conclusions
  of Theorem 5.8 from SC, SM, MIN, `η ≤ 1/L_F`, and Assumption 5.4 for the
  exact inner iterates.

## Relation to Assumption 5.5

SC and SM are the first-order characterizations of `μ_F`-strong convexity on
`X_R` and of the upper bound implied by an `L_F`-Lipschitz gradient. They are
hypotheses on the pair `(F, gradF)`: `gradF` is not required to be the
derivative of `F`, and the Lipschitz bound `L_F ≤ L_σ` that Appendix A.4
obtains from Assumptions 5.1 and 5.2 is not derived in this module. Convexity
of `X_R` is not used, because SC is assumed for every pair of points of `X`.
The conditions on the stochastic gradient remain hypotheses on conditional
expectations in this module; `SamplingModel` derives them for uniform draws
with replacement. `GLMSmoothness` derives SC and SM for the GLM objective from
the standard definitions and from Assumptions 5.1 and 5.2.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## The conditions on the objective -/

/-- First-order form of `μ`-strong convexity of `F` on the set `X`, with
`gradF` in the role of the gradient: for `x, y ∈ X`,

  `F(x) + ⟨gradF(x), y - x⟩ + (μ/2) ‖y - x‖₂² ≤ F(y)`.

Assumption 5.5 requires `F` to be `μ_F`-strongly convex on `X_R`. -/
def FirstOrderStronglyConvexOn {n : ℕ} (F : (Fin n → ℝ) → ℝ)
    (gradF : (Fin n → ℝ) → Fin n → ℝ) (X : Set (Fin n → ℝ)) (μ : ℝ) : Prop :=
  ∀ x ∈ X, ∀ y ∈ X,
    F x + ∑ i : Fin n, gradF x i * (y i - x i)
      + (μ / 2) * vecNorm2 (fun i => y i - x i) ^ 2 ≤ F y

/-- First-order upper bound of an `L`-smooth function, with `gradF` in the role
of the gradient: for all `x` and `y`,

  `F(y) ≤ F(x) + ⟨gradF(x), y - x⟩ + (L/2) ‖y - x‖₂²`.

Assumption 5.5 requires `F` to be `L_F`-smooth on `ℝⁿ`; an `L_F`-Lipschitz
gradient implies this bound. -/
def FirstOrderSmooth {n : ℕ} (F : (Fin n → ℝ) → ℝ)
    (gradF : (Fin n → ℝ) → Fin n → ℝ) (L : ℝ) : Prop :=
  ∀ x y : Fin n → ℝ,
    F y ≤ F x + ∑ i : Fin n, gradF x i * (y i - x i)
      + (L / 2) * vecNorm2 (fun i => y i - x i) ^ 2

/-! ## Consequences used in Appendix A.4 -/

/-- `‖y - x‖₂² = ‖x - y‖₂²`. -/
theorem vecNorm2_sub_sq_comm {n : ℕ} (x y : Fin n → ℝ) :
    vecNorm2 (fun i => y i - x i) ^ 2 = vecNorm2 (fun i => x i - y i) ^ 2 := by
  rw [vecNorm2_sq, vecNorm2_sq]
  unfold vecNorm2Sq
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Strong convexity on `X`, applied at `x ∈ X` and `x⋆ ∈ X` (Appendix A.4):

  `F(x) - F(x⋆) + (μ/2) ‖x - x⋆‖₂² ≤ ⟨gradF(x), x - x⋆⟩`. -/
theorem inner_grad_ge_of_strongly_convex {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (xstar : Fin n → ℝ) (μ : ℝ)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hxstar : xstar ∈ X) (x : Fin n → ℝ) (hx : x ∈ X) :
    F x - F xstar + (μ / 2) * vecNorm2 (fun i => x i - xstar i) ^ 2 ≤
      ∑ i : Fin n, gradF x i * (x i - xstar i) := by
  have h := hSC x hx xstar hxstar
  have hneg : ∑ i : Fin n, gradF x i * (xstar i - x i) =
      -∑ i : Fin n, gradF x i * (x i - xstar i) := by
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hneg, vecNorm2_sub_sq_comm x xstar] at h
  linarith

/-- Smoothness on `ℝⁿ` and `F(x - gradF(x)/L) ≥ F(x⋆)` (Appendix A.4):

  `‖gradF(x)‖₂² ≤ 2 L (F(x) - F(x⋆))` for every `x`. -/
theorem grad_sq_le_of_smooth {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (xstar : Fin n → ℝ) (L : ℝ) (hL : 0 < L)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (x : Fin n → ℝ) :
    vecNorm2 (gradF x) ^ 2 ≤ 2 * L * (F x - F xstar) := by
  have hLne : L ≠ 0 := ne_of_gt hL
  have h :
      F (fun i => x i - gradF x i / L) ≤
        F x + ∑ i : Fin n, gradF x i * ((x i - gradF x i / L) - x i)
          + (L / 2) *
              vecNorm2 (fun i => (x i - gradF x i / L) - x i) ^ 2 :=
    hSM x (fun i => x i - gradF x i / L)
  have hinner :
      ∑ i : Fin n, gradF x i * ((x i - gradF x i / L) - x i) =
        -(vecNorm2 (gradF x) ^ 2 / L) := by
    rw [vecNorm2_sq]
    unfold vecNorm2Sq
    rw [Finset.sum_div, ← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    field_simp
    ring
  have hsq :
      vecNorm2 (fun i => (x i - gradF x i / L) - x i) ^ 2 =
        vecNorm2 (gradF x) ^ 2 / L ^ 2 := by
    rw [vecNorm2_sq, vecNorm2_sq]
    unfold vecNorm2Sq
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    field_simp
    ring
  have hhalf :
      (L / 2) * (vecNorm2 (gradF x) ^ 2 / L ^ 2) =
        (vecNorm2 (gradF x) ^ 2 / L) / 2 := by
    field_simp
  have hm := hmin (fun i => x i - gradF x i / L)
  rw [hinner, hsq, hhalf] at h
  have hc : vecNorm2 (gradF x) ^ 2 / L ≤ 2 * (F x - F xstar) := by
    linarith
  have hmul : vecNorm2 (gradF x) ^ 2 = L * (vecNorm2 (gradF x) ^ 2 / L) := by
    field_simp
  rw [hmul]
  calc
    L * (vecNorm2 (gradF x) ^ 2 / L) ≤ L * (2 * (F x - F xstar)) :=
      mul_le_mul_of_nonneg_left hc (le_of_lt hL)
    _ = 2 * L * (F x - F xstar) := by ring

/-- `gradF(x⋆) = 0` at an unconstrained minimizer `x⋆`. Assumption 5.5 states
this condition; under the first-order smoothness bound it follows from
minimality. -/
theorem grad_eq_zero_of_smooth_of_minimizer {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (xstar : Fin n → ℝ) (L : ℝ) (hL : 0 < L)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (i : Fin n) :
    gradF xstar i = 0 := by
  have h := grad_sq_le_of_smooth F gradF xstar L hL hSM hmin xstar
  rw [vecNorm2_sq] at h
  unfold vecNorm2Sq at h
  have hsum : ∑ j : Fin n, gradF xstar j ^ 2 = 0 :=
    le_antisymm (by linarith)
      (Finset.sum_nonneg (fun j _ => sq_nonneg (gradF xstar j)))
  have hi : gradF xstar i ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => sq_nonneg (gradF xstar j))).mp hsum i (Finset.mem_univ i)
  exact pow_eq_zero_iff (two_ne_zero) |>.mp hi

/-- Final-loss inequality of Theorem 5.8 (Appendix A.4): smoothness at `x⋆`
with `gradF(x⋆) = 0` gives

  `F(y) - F(x⋆) ≤ (L/2) ‖y - x⋆‖₂²` for every `y`.

This is the hypothesis `hloss` of `casgd_paper_global_finite_horizon`. -/
theorem loss_gap_le_of_smooth {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (xstar : Fin n → ℝ) (L : ℝ) (hL : 0 < L)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (y : Fin n → ℝ) :
    F y - F xstar ≤ (L / 2) * vecNorm2 (fun i => y i - xstar i) ^ 2 := by
  have h := hSM xstar y
  have hzero : ∑ i : Fin n, gradF xstar i * (y i - xstar i) = 0 := by
    apply Finset.sum_eq_zero
    intro i _
    rw [grad_eq_zero_of_smooth_of_minimizer F gradF xstar L hL hSM hmin i]
    ring
  rw [hzero] at h
  linarith

/-- Strong monotonicity at `x⋆`: for `x ∈ X`,

  `μ ‖x - x⋆‖₂² ≤ ⟨gradF(x), x - x⋆⟩`.

This is the hypothesis `hstrong` of `casgd_paper_global_finite_horizon`. It
follows from strong convexity applied at `(x, x⋆)` and at `(x⋆, x)` and from
`gradF(x⋆) = 0`. -/
theorem strong_monotone_of_strongly_convex {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (xstar : Fin n → ℝ) (μ L : ℝ) (hL : 0 < L)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (x : Fin n → ℝ) (hx : x ∈ X) :
    μ * vecNorm2 (fun i => x i - xstar i) ^ 2 ≤
      ∑ i : Fin n, gradF x i * (x i - xstar i) := by
  have h1 := inner_grad_ge_of_strongly_convex F gradF X xstar μ hSC hxstar x hx
  have h2 := hSC xstar hxstar x hx
  have hzero : ∑ i : Fin n, gradF xstar i * (x i - xstar i) = 0 := by
    apply Finset.sum_eq_zero
    intro i _
    rw [grad_eq_zero_of_smooth_of_minimizer F gradF xstar L hL hSM hmin i]
    ring
  rw [hzero] at h2
  linarith

/-- `μ ≤ L` when strong convexity on `X` and smoothness hold for the same pair
`(F, gradF)` and `X` contains two distinct points `x ≠ y`. -/
theorem strong_convexity_le_smoothness {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (μ L : ℝ)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF L)
    (x y : Fin n → ℝ) (hx : x ∈ X) (hy : y ∈ X) (hxy : y ≠ x) :
    μ ≤ L := by
  have h1 := hSC x hx y hy
  have h2 := hSM x y
  have hpos : 0 < vecNorm2 (fun i => y i - x i) ^ 2 := by
    rw [vecNorm2_sq]
    unfold vecNorm2Sq
    obtain ⟨j, hj⟩ : ∃ j, y j ≠ x j := by
      by_contra hcon
      push_neg at hcon
      exact hxy (funext hcon)
    have hjpos : 0 < (y j - x j) ^ 2 := by
      have : y j - x j ≠ 0 := sub_ne_zero.mpr hj
      positivity
    calc
      0 < (y j - x j) ^ 2 := hjpos
      _ ≤ ∑ i : Fin n, (y i - x i) ^ 2 :=
        Finset.single_le_sum (f := fun i : Fin n => (y i - x i) ^ 2)
          (fun i _ => sq_nonneg _) (Finset.mem_univ j)
  by_contra hcon
  push_neg at hcon
  have : (L / 2) * vecNorm2 (fun i => y i - x i) ^ 2 <
      (μ / 2) * vecNorm2 (fun i => y i - x i) ^ 2 :=
    mul_lt_mul_of_pos_right (by linarith) hpos
  linarith

/-! ## One exact gradient step -/

/-- `‖x - η g - x⋆‖₂² = ‖x - x⋆‖₂² - 2 η ⟨g, x - x⋆⟩ + η² ‖g‖₂²`. -/
theorem gradient_step_sq_dist_eq {n : ℕ} (η : ℝ) (x xstar g : Fin n → ℝ) :
    vecNorm2 (fun i => x i - η * g i - xstar i) ^ 2 =
      vecNorm2 (fun i => x i - xstar i) ^ 2
        - 2 * η * (∑ i : Fin n, g i * (x i - xstar i))
        + η ^ 2 * vecNorm2 g ^ 2 := by
  rw [vecNorm2_sq, vecNorm2_sq, vecNorm2_sq]
  unfold vecNorm2Sq
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The combination of strong convexity and smoothness used in Appendix A.4:
for `x ∈ X` and `η ≥ 0`,

  `-2 η ⟨g, x - x⋆⟩ + η² ‖g‖₂² ≤ -μ η ‖x - x⋆‖₂² - 2 η (1 - η L) (F(x) - F(x⋆))`,

with `g = gradF(x)`. The condition `η ≤ 1/L` is not needed for this
inequality; it makes the last term nonpositive. -/
theorem gradient_step_cross_terms_le_of_optimization_model {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (xstar : Fin n → ℝ) (η μ L : ℝ)
    (hη0 : 0 ≤ η) (hL : 0 < L)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (x : Fin n → ℝ) (hx : x ∈ X) :
    -(2 * η) * (∑ i : Fin n, gradF x i * (x i - xstar i))
        + η ^ 2 * vecNorm2 (gradF x) ^ 2 ≤
      -(μ * η) * vecNorm2 (fun i => x i - xstar i) ^ 2
        - 2 * η * (1 - η * L) * (F x - F xstar) := by
  have h1 := inner_grad_ge_of_strongly_convex F gradF X xstar μ hSC hxstar x hx
  have h2 := grad_sq_le_of_smooth F gradF xstar L hL hSM hmin x
  have h1' := mul_le_mul_of_nonneg_left h1 (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hη0)
  have h2' := mul_le_mul_of_nonneg_left h2 (sq_nonneg η)
  nlinarith [h1', h2']

/-- One exact gradient step under the optimization model (Appendix A.4): for
`x ∈ X` and `η ≥ 0`,

  `‖x - η gradF(x) - x⋆‖₂² ≤ (1 - μ η) ‖x - x⋆‖₂² - 2 η (1 - η L) (F(x) - F(x⋆))`. -/
theorem gradient_step_sq_dist_le_of_optimization_model {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (xstar : Fin n → ℝ) (η μ L : ℝ)
    (hη0 : 0 ≤ η) (hL : 0 < L)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (x : Fin n → ℝ) (hx : x ∈ X) :
    vecNorm2 (fun i => x i - η * gradF x i - xstar i) ^ 2 ≤
      (1 - μ * η) * vecNorm2 (fun i => x i - xstar i) ^ 2
        - 2 * η * (1 - η * L) * (F x - F xstar) := by
  have h := gradient_step_cross_terms_le_of_optimization_model
    F gradF X xstar η μ L hη0 hL hSC hSM hmin hxstar x hx
  rw [gradient_step_sq_dist_eq]
  linarith

/-- Contraction of one exact gradient step for `η ≤ 1/L` (Appendix A.4): for
`x ∈ X`,

  `‖x - η gradF(x) - x⋆‖₂² ≤ (1 - μ η) ‖x - x⋆‖₂²`.

The conclusion is that of `gradient_step_contract_of_strong_smooth`, with
strong convexity on `X`, smoothness, and minimality of `x⋆` in place of the
hypotheses `hstrong` and `hsmooth`. -/
theorem gradient_step_contract_of_optimization_model {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (xstar : Fin n → ℝ) (η μ L : ℝ)
    (hη0 : 0 ≤ η) (hL : 0 < L) (hηL : η ≤ 1 / L)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (x : Fin n → ℝ) (hx : x ∈ X) :
    vecNorm2 (fun i => x i - η * gradF x i - xstar i) ^ 2 ≤
      (1 - μ * η) * vecNorm2 (fun i => x i - xstar i) ^ 2 := by
  have h := gradient_step_sq_dist_le_of_optimization_model
    F gradF X xstar η μ L hη0 hL hSC hSM hmin hxstar x hx
  have hηL' : η * L ≤ 1 := (le_div_iff₀ hL).mp hηL
  have hgap : 0 ≤ F x - F xstar := sub_nonneg.mpr (hmin x)
  have hdrop : 0 ≤ 2 * η * (1 - η * L) * (F x - F xstar) :=
    mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) hη0) (by linarith)) hgap
  linarith

/-! ## One step of mini-batch SGD -/

/-- One step of mini-batch SGD in expectation under the optimization model
(Appendix A.4). The stochastic gradient at `x ∈ X` is `gradF(x) + noise`.
Suppose `E⟨x - η gradF(x) - x⋆, noise⟩ = 0` (`hcross`) and
`E‖noise‖₂² ≤ varianceBudget` (`hvar`). For `0 ≤ η ≤ 1/L`,

  `E‖x - η (gradF(x) + noise) - x⋆‖₂² ≤ (1 - μ η) ‖x - x⋆‖₂² + η² varianceBudget`.

The conclusion is that of `expected_sgd_step_contraction_from_moments`, with
strong convexity on `X`, smoothness, and minimality of `x⋆` in place of
`hstrong` and `hsmooth`. -/
theorem expected_sgd_step_contraction_of_optimization_model {Ω : Type} {n : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (xstar : Fin n → ℝ)
    (η μ L varianceBudget : ℝ)
    (hη0 : 0 ≤ η) (hL : 0 < L) (hηL : η ≤ 1 / L)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (x : Fin n → ℝ) (hx : x ∈ X) (noise : Ω → Fin n → ℝ)
    (hcross : E (fun ω =>
        ∑ i : Fin n, (x i - η * gradF x i - xstar i) * noise ω i) = 0)
    (hvar : E (fun ω => vecNorm2 (noise ω) ^ 2) ≤ varianceBudget) :
    E (fun ω =>
        vecNorm2 (fun i => x i - η * (gradF x i + noise ω i) - xstar i) ^ 2) ≤
      (1 - μ * η) * vecNorm2 (fun i => x i - xstar i) ^ 2
        + η ^ 2 * varianceBudget := by
  -- Moment expansion around the point `x - η gradF(x)`, taken from
  -- `expected_sgd_step_contraction_from_moments` with zero gradient there.
  have hzero : vecNorm2 (fun _ : Fin n => (0 : ℝ)) ^ 2 = 0 := by
    rw [vecNorm2_sq]
    simp [vecNorm2Sq]
  have hnoise :=
    expected_sgd_step_contraction_from_moments E hE η 0 varianceBudget
      (fun i => x i - η * gradF x i) xstar (fun _ => 0) noise hη0
      (by simp) (by rw [hzero]; simp)
      (by
        have hfun :
            (fun ω => ∑ i : Fin n,
                (x i - η * gradF x i - η * 0 - xstar i) * noise ω i) =
              fun ω => ∑ i : Fin n,
                (x i - η * gradF x i - xstar i) * noise ω i := by
          funext ω
          apply Finset.sum_congr rfl
          intro i _
          ring
        rw [hfun]
        exact hcross)
      hvar
  have hfun :
      (fun ω =>
        vecNorm2 (fun i => x i - η * (gradF x i + noise ω i) - xstar i) ^ 2) =
      fun ω =>
        vecNorm2
          (fun i => x i - η * gradF x i - η * (0 + noise ω i) - xstar i) ^ 2 := by
    funext ω
    congr 2
    funext i
    ring
  have hdet := gradient_step_contract_of_optimization_model
    F gradF X xstar η μ L hη0 hL hηL hSC hSM hmin hxstar x hx
  rw [hfun]
  linarith

/-- Conditional form of `expected_sgd_step_contraction_of_optimization_model`:
the same bound for `Y ↦ CE k Y ω0`, with the cross-term hypothesis and the
second-moment hypothesis stated conditionally. -/
theorem conditional_sgd_step_contraction_of_optimization_model
    {Ω : Type} {n : ℕ}
    {E : (Ω → ℝ) → ℝ} (CE : ℕ → (Ω → ℝ) → Ω → ℝ)
    (hCE : IsConditionalExpectation E CE) (k : ℕ)
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (xstar : Fin n → ℝ)
    (η μ L varianceBudget : ℝ)
    (hη0 : 0 ≤ η) (hL : 0 < L) (hηL : η ≤ 1 / L)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (x : Fin n → ℝ) (hx : x ∈ X) (noise : Ω → Fin n → ℝ) (ω0 : Ω)
    (hcross :
      CE k (fun ω =>
        ∑ i : Fin n, (x i - η * gradF x i - xstar i) * noise ω i) ω0 = 0)
    (hvar : CE k (fun ω => vecNorm2 (noise ω) ^ 2) ω0 ≤ varianceBudget) :
    CE k (fun ω =>
        vecNorm2 (fun i => x i - η * (gradF x i + noise ω i) - xstar i) ^ 2)
        ω0 ≤
      (1 - μ * η) * vecNorm2 (fun i => x i - xstar i) ^ 2
        + η ^ 2 * varianceBudget :=
  expected_sgd_step_contraction_of_optimization_model
    (fun Y => CE k Y ω0) (conditionalExpectationPointIsExpectation hCE k ω0)
    F gradF X xstar η μ L varianceBudget hη0 hL hηL hSC hSM hmin hxstar
    x hx noise hcross hvar

/-- Conditional one-step contraction of mini-batch SGD under the optimization
model, from componentwise conditional unbiasedness (`hunbiased`) and a
conditional second-moment bound (`hvar`), the two conditions on the stochastic
gradient in Assumption 5.5. -/
theorem conditional_sgd_step_contraction_of_optimization_model_unbiased
    {Ω : Type} {n : ℕ}
    {E : (Ω → ℝ) → ℝ} (CE : ℕ → (Ω → ℝ) → Ω → ℝ)
    (hCE : IsConditionalExpectation E CE) (k : ℕ)
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (xstar : Fin n → ℝ)
    (η μ L varianceBudget : ℝ)
    (hη0 : 0 ≤ η) (hL : 0 < L) (hηL : η ≤ 1 / L)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (x : Fin n → ℝ) (hx : x ∈ X) (noise : Ω → Fin n → ℝ) (ω0 : Ω)
    (hunbiased : ∀ i, CE k (fun ω => noise ω i) ω0 = 0)
    (hvar : CE k (fun ω => vecNorm2 (noise ω) ^ 2) ω0 ≤ varianceBudget) :
    CE k (fun ω =>
        vecNorm2 (fun i => x i - η * (gradF x i + noise ω i) - xstar i) ^ 2)
        ω0 ≤
      (1 - μ * η) * vecNorm2 (fun i => x i - xstar i) ^ 2
        + η ^ 2 * varianceBudget :=
  conditional_sgd_step_contraction_of_optimization_model CE hCE k
    F gradF X xstar η μ L varianceBudget hη0 hL hηL hSC hSM hmin hxstar
    x hx noise ω0
    (conditional_cross_term_zero_of_unbiased CE hCE k
      (fun i => x i - η * gradF x i - xstar i) noise ω0 hunbiased)
    hvar

/-! ## The convergence bound -/

/-- SGD convergence with a per-block perturbation (Theorem 5.8, Eq. (15)) under
the optimization model of Assumption 5.5.

Let `x̂_0 = x0` and `x̂_{h+1} = Φ_h(x̂_h) + e_h` for `h < M`, where `Φ_h` is the
composition of the `s` inner steps `step h t` and `‖e_h‖₂ ≤ ρ` (`herr`).
Suppose:

* `hSC`, `hSM`, `hmin`, `hxstar`: `F` is `μ`-strongly convex on `X` and
  `LF`-smooth in first-order form with respect to `gradF`, and `xstar ∈ X`
  minimizes `F` over `ℝⁿ`;
* `hηL`: `η ≤ 1/L_F`;
* `hXR`: for `h < M` and `t < s`, the iterate before inner step `t` of block
  `h` lies in `X` for every outcome (Assumption 5.4 for the exact inner
  iterates);
* `hX2`: `X` contains a point other than `xstar`, which holds when `xstar` is
  an interior point of `X_R` and `n ≥ 1`. With `hSC` and `hSM` it gives
  `μ ≤ L_F`, hence `0 ≤ 1 - μ η`;
* `hsgdLaw`: conditionally on level `h * s + t`, the expected squared distance
  to `x⋆` after the inner step equals that of the SGD step
  `x - η (gradF(x) + noise)`;
* `hunbiased`, `hvar`: the noise has conditional mean zero and conditional
  second moment at most `σ_F² / b`.

If `χ > 0` and `ω = (1 + χ) (1 - μ η)^s < 1`, then

  `E‖x̂_M - x⋆‖₂² ≤ ω^M ‖x0 - x⋆‖₂² + (1 - ω^M) R_χ²`

and `E[F(x̂_M) - F(x⋆)] ≤ (L_F/2) E‖x̂_M - x⋆‖₂²`. The third conjunct combines
the two bounds.

The conclusion is that of `casgd_paper_global_finite_horizon`. Its hypotheses
`hstrong`, `hsmooth`, `hloss`, and `0 ≤ 1 - μ η` are derived here; the step
size ranges up to `1/L_F` as in Assumption 5.5. The conditions `hsgdLaw`,
`hunbiased`, and `hvar` on the stochastic gradient, the perturbation bound
`herr` for every outcome, and the deterministic initial iterate `hinit` remain
hypotheses. -/
theorem casgd_paper_global_finite_horizon_of_optimization_model
    {Ω : Type} {nloc : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (CE : ℕ → (Ω → ℝ) → Ω → ℝ) (hCE : IsConditionalExpectation E CE)
    (s M batch : ℕ) (η μ σg2 χ ρ LF : ℝ)
    (hη : 0 < η) (hμ : 0 < μ) (hbatch : 0 < batch)
    (hLF : 0 < LF) (hηL : η ≤ 1 / LF)
    (hχ : 0 < χ) (hρ0 : 0 ≤ ρ)
    (hq1 : (1 + χ) * (1 - μ * η) ^ s < 1)
    (F : (Fin nloc → ℝ) → ℝ) (gradF : (Fin nloc → ℝ) → Fin nloc → ℝ)
    (X : Set (Fin nloc → ℝ))
    (xhat : ℕ → Ω → Fin nloc → ℝ)
    (x0 xstar : Fin nloc → ℝ)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF LF)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (hX2 : ∃ y ∈ X, y ≠ xstar)
    (step : ℕ → ℕ → (Ω → Fin nloc → ℝ) → Ω → Fin nloc → ℝ)
    (noise : ℕ → ℕ → (Ω → Fin nloc → ℝ) →
      Ω → Ω → Fin nloc → ℝ)
    (e : ℕ → Ω → Fin nloc → ℝ)
    (hinit : ∀ ω, xhat 0 ω = x0)
    (hstep : ∀ h, h < M → ∀ ω,
      xhat (h + 1) ω =
        fun i => stochasticBlockState (step h) s (xhat h) ω i + e h ω i)
    (hXR : ∀ h, h < M → ∀ t, t < s → ∀ ω,
      stochasticBlockState (step h) t (xhat h) ω ∈ X)
    (hsgdLaw : ∀ h, h < M → ∀ t, t < s → ∀ ω0,
      CE (h * s + t)
          (fun ω => vecNorm2
            (fun i =>
              stochasticBlockState (step h) (t + 1) (xhat h) ω i - xstar i) ^ 2)
          ω0 =
        CE (h * s + t)
          (fun ω => vecNorm2
            (fun i =>
              stochasticBlockState (step h) t (xhat h) ω0 i
                - η *
                    (gradF (stochasticBlockState (step h) t (xhat h) ω0) i
                      + noise h t (stochasticBlockState (step h) t (xhat h))
                          ω0 ω i)
                - xstar i) ^ 2)
          ω0)
    (hunbiased : ∀ h, h < M → ∀ t, t < s → ∀ ω0 i,
      CE (h * s + t)
          (fun ω =>
            noise h t (stochasticBlockState (step h) t (xhat h)) ω0 ω i)
          ω0 = 0)
    (hvar : ∀ h, h < M → ∀ t, t < s → ∀ ω0,
      CE (h * s + t)
          (fun ω =>
            vecNorm2
              (noise h t (stochasticBlockState (step h) t (xhat h)) ω0 ω) ^ 2)
          ω0 ≤ σg2 / batch)
    (herr : ∀ h, h < M → ∀ ω, vecNorm2 (e h ω) ≤ ρ) :
    expectedSqDist E xhat xstar M ≤
        paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M
      ∧
    (expectedLossGap E F xhat xstar M ≤
        (LF / 2) * expectedSqDist E xhat xstar M
      ∧
    expectedLossGap E F xhat xstar M ≤
        (LF / 2) * paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M) := by
  have hη0 : 0 ≤ η := le_of_lt hη
  have hLF0 : 0 ≤ LF := le_of_lt hLF
  have hμne : μ ≠ 0 := ne_of_gt hμ
  have hηne : η ≠ 0 := ne_of_gt hη
  have hbatchR : (batch : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hbatch)
  have hμL : μ ≤ LF := by
    obtain ⟨y, hy, hyne⟩ := hX2
    exact strong_convexity_le_smoothness F gradF X μ LF hSC hSM
      xstar y hxstar hy hyne
  have ha1 : 0 ≤ 1 - μ * η := by
    have hηL' : η * LF ≤ 1 := (le_div_iff₀ hLF).mp hηL
    have : μ * η ≤ LF * η := mul_le_mul_of_nonneg_right hμL hη0
    linarith
  have hloss : ∀ ω,
      F (xhat M ω) - F xstar ≤
        (LF / 2) * vecNorm2 (fun i => xhat M ω i - xstar i) ^ 2 :=
    fun ω => loss_gap_le_of_smooth F gradF xstar LF hLF hSM hmin (xhat M ω)
  have hnu :
      (∑ k ∈ Finset.range s, (1 - μ * η) ^ k) *
          (η ^ 2 * (σg2 / batch))
        = paperVarianceNeighborhood μ η σg2 batch s := by
    calc
      (∑ k ∈ Finset.range s, (1 - μ * η) ^ k) *
            (η ^ 2 * (σg2 / batch))
          =
          (∑ k ∈ Finset.range s, (1 - μ * η) ^ k) *
            (η ^ 2 * σg2 / (batch : ℝ)) := by ring
      _ = η * σg2 * (1 - (1 - μ * η) ^ s) / (μ * (batch : ℝ)) :=
        paper_nu_s_eq_geometric_variance μ η σg2 (batch : ℝ) s
          hμne hηne hbatchR
      _ = paperVarianceNeighborhood μ η σg2 batch s := by
        rfl
  have hstepc : ∀ h, h < M → ∀ t, t < s → ∀ ω0,
      CE (h * s + t)
          (fun ω => vecNorm2
            (fun i =>
              stochasticBlockState (step h) (t + 1) (xhat h) ω i - xstar i) ^ 2)
          ω0 ≤
        (1 - μ * η) *
            vecNorm2
              (fun i =>
                stochasticBlockState (step h) t (xhat h) ω0 i - xstar i) ^ 2
          + η ^ 2 * (σg2 / batch) := by
    intro h hh t ht ω0
    rw [hsgdLaw h hh t ht ω0]
    exact conditional_sgd_step_contraction_of_optimization_model_unbiased
      CE hCE (h * s + t) F gradF X xstar η μ LF (σg2 / batch)
      hη0 hLF hηL hSC hSM hmin hxstar
      (stochasticBlockState (step h) t (xhat h) ω0) (hXR h hh t ht ω0)
      (noise h t (stochasticBlockState (step h) t (xhat h)) ω0) ω0
      (hunbiased h hh t ht ω0) (hvar h hh t ht ω0)
  let Phi : ℕ → Ω → Fin nloc → ℝ :=
    fun h => stochasticBlockState (step h) s (xhat h)
  have hcontract : ∀ h, h < M →
      E (fun ω => vecNorm2 (fun i => Phi h ω i - xstar i) ^ 2) ≤
        (1 - μ * η) ^ s * expectedSqDist E xhat xstar h
          + paperVarianceNeighborhood μ η σg2 batch s := by
    intro h hh
    have hb :=
      expected_block_contraction_of_conditional_step_vec_upto
        E hE CE hCE (step h) xstar
        (1 - μ * η) (η ^ 2 * (σg2 / batch)) ha1
        (h * s) (xhat h) s (hstepc h hh)
    simpa [Phi, expectedSqDist, expectedVecSqDist, hnu] using hb
  have herrE : ∀ h, h < M →
      E (fun ω => vecNorm2 (e h ω) ^ 2) ≤ ρ ^ 2 := by
    intro h hh
    exact expected_sq_error_le_of_pathwise_bound E hE (e h) ρ hρ0 (herr h hh)
  have hdist :=
    casgd_global_convergence_expected_vec_finite_horizon
      E hE xhat xstar Phi e
      ((1 - μ * η) ^ s)
      (paperVarianceNeighborhood μ η σg2 batch s)
      ρ χ hχ (pow_nonneg ha1 s) hq1 M
      (by
        intro h hh ω
        exact hstep h hh ω)
      hcontract herrE
  have hinitDist :
      expectedSqDist E xhat xstar 0 =
        vecNorm2 (fun i => x0 i - xstar i) ^ 2 := by
    unfold expectedSqDist
    rw [show
      (fun ω => vecNorm2 (fun i => xhat 0 ω i - xstar i) ^ 2)
        =
      (fun _ : Ω => vecNorm2 (fun i => x0 i - xstar i) ^ 2) by
        funext ω
        rw [hinit ω]]
    exact hE.const _
  have hdistPaper :
      expectedSqDist E xhat xstar M ≤
        paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M := by
    simpa [paperGlobalDistanceBound, hinitDist] using hdist
  exact ⟨hdistPaper,
    expected_loss_gap_le_of_sqdist
      E hE F (xhat M) xstar LF
      (expectedSqDist E xhat xstar M)
      hLF0 hloss le_rfl,
    expected_loss_gap_le_of_sqdist
      E hE F (xhat M) xstar LF
      (paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M)
      hLF0 hloss hdistPaper⟩

end SStep.CASGD
