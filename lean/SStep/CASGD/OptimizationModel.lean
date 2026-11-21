import LeanFpAnalysis.FP.Analysis.MatrixAlgebra

/-!
# The optimization model of Assumption 5.5 and the deterministic steps of Appendix A.4

Assumption 5.5 enters in first-order form for a function `F`, a map `gradF`, a
set `X` (the region `X_R`), and a point `xstar`: `FirstOrderStronglyConvexOn`
on `X`, `FirstOrderSmooth` on `ℝⁿ`, and `F xstar ≤ F y` for all `y`, with
`xstar ∈ X`. Convexity of `X` is not used, and the bound `L_F ≤ L_σ` of
Appendix A.4 is not derived here; `GLMSmoothness` derives the two first-order
conditions for the GLM objective from the standard definitions and from
Assumptions 5.1 and 5.2.

Headline results, none of which involves an expectation:
`gradient_step_contract_of_optimization_model`, `loss_gap_le_of_smooth`,
`young_sq_vec`, `global_convergence_upto`, and the right-hand side
`paperGlobalDistanceBound` of Eq. (15).
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## The conditions on the objective -/

/-- First-order form of `μ`-strong convexity of `F` on the set `X`: for
`x, y ∈ X`,

  `F(x) + ⟨gradF(x), y - x⟩ + (μ/2) ‖y - x‖₂² ≤ F(y)`.

Assumption 5.5 requires `F` to be `μ_F`-strongly convex on `X_R`. Here `gradF`
is not required to be the derivative of `F`. -/
def FirstOrderStronglyConvexOn {n : ℕ} (F : (Fin n → ℝ) → ℝ)
    (gradF : (Fin n → ℝ) → Fin n → ℝ) (X : Set (Fin n → ℝ)) (μ : ℝ) : Prop :=
  ∀ x ∈ X, ∀ y ∈ X,
    F x + ∑ i : Fin n, gradF x i * (y i - x i)
      + (μ / 2) * vecNorm2 (fun i => y i - x i) ^ 2 ≤ F y

/-- First-order form of `L`-smoothness of `F`: for all `x` and `y`,

  `F(y) ≤ F(x) + ⟨gradF(x), y - x⟩ + (L/2) ‖y - x‖₂²`.

Assumption 5.5 requires `F` to be `L_F`-smooth on `ℝⁿ`; an `L_F`-Lipschitz
gradient implies this bound. Here `gradF` is not required to be the derivative
of `F`. -/
def FirstOrderSmooth {n : ℕ} (F : (Fin n → ℝ) → ℝ)
    (gradF : (Fin n → ℝ) → Fin n → ℝ) (L : ℝ) : Prop :=
  ∀ x y : Fin n → ℝ,
    F y ≤ F x + ∑ i : Fin n, gradF x i * (y i - x i)
      + (L / 2) * vecNorm2 (fun i => y i - x i) ^ 2

/-! ## One exact gradient step and the final-loss inequality -/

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
    exact Finset.sum_congr rfl fun i _ => by ring
  have hsq : vecNorm2 (fun i => xstar i - x i) ^ 2 =
      vecNorm2 (fun i => x i - xstar i) ^ 2 := by
    simp only [vecNorm2_sq, vecNorm2Sq]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hneg, hsq] at h
  linarith

/-- Smoothness on `ℝⁿ` and `F(x - gradF(x)/L) ≥ F(x⋆)` (Appendix A.4):

  `‖gradF(x)‖₂² ≤ 2 L (F(x) - F(x⋆))` for every `x`. -/
theorem grad_sq_le_of_smooth {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (xstar : Fin n → ℝ) (L : ℝ) (hL : 0 < L)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (x : Fin n → ℝ) :
    vecNorm2 (gradF x) ^ 2 ≤ 2 * L * (F x - F xstar) := by
  have h := hSM x (fun i => x i - gradF x i / L)
  have hm := hmin (fun i => x i - gradF x i / L)
  have hinner : ∑ i : Fin n, gradF x i * (x i - gradF x i / L - x i) =
      -(vecNorm2 (gradF x) ^ 2 / L) := by
    rw [vecNorm2_sq, vecNorm2Sq, Finset.sum_div, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hsq : vecNorm2 (fun i => x i - gradF x i / L - x i) ^ 2 =
      vecNorm2 (gradF x) ^ 2 / L ^ 2 := by
    rw [vecNorm2_sq, vecNorm2_sq, vecNorm2Sq, vecNorm2Sq, Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hhalf : L / 2 * (vecNorm2 (gradF x) ^ 2 / L ^ 2) =
      vecNorm2 (gradF x) ^ 2 / L / 2 := by
    field_simp
  rw [hinner, hsq, hhalf] at h
  have hc : vecNorm2 (gradF x) ^ 2 / L ≤ 2 * (F x - F xstar) := by linarith
  linarith [(div_le_iff₀ hL).mp hc]

/-- Final-loss inequality of Theorem 5.8 (Appendix A.4):

  `F(y) - F(x⋆) ≤ (L/2) ‖y - x⋆‖₂²` for every `y`.

Assumption 5.5 states `gradF(x⋆) = 0`; here it follows from smoothness and
minimality of `x⋆`. -/
theorem loss_gap_le_of_smooth {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (xstar : Fin n → ℝ) (L : ℝ) (hL : 0 < L)
    (hSM : FirstOrderSmooth F gradF L)
    (hmin : ∀ y, F xstar ≤ F y) (y : Fin n → ℝ) :
    F y - F xstar ≤ (L / 2) * vecNorm2 (fun i => y i - xstar i) ^ 2 := by
  have hg := grad_sq_le_of_smooth F gradF xstar L hL hSM hmin xstar
  rw [sub_self, mul_zero] at hg
  have hg0 : vecNorm2 (gradF xstar) = 0 :=
    pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm hg (sq_nonneg _))
  have hcs := abs_vecInnerProduct_le_vecNorm2_mul (gradF xstar) (fun i => y i - xstar i)
  rw [hg0, zero_mul] at hcs
  have hzero : ∑ i : Fin n, gradF xstar i * (y i - xstar i) ≤ 0 :=
    (le_abs_self _).trans hcs
  linarith [hSM xstar y]

/-- `‖x - η g - x⋆‖₂² = ‖x - x⋆‖₂² - 2 η ⟨g, x - x⋆⟩ + η² ‖g‖₂²`. -/
theorem gradient_step_sq_dist_eq {n : ℕ} (η : ℝ) (x xstar g : Fin n → ℝ) :
    vecNorm2 (fun i => x i - η * g i - xstar i) ^ 2 =
      vecNorm2 (fun i => x i - xstar i) ^ 2
        - 2 * η * (∑ i : Fin n, g i * (x i - xstar i))
        + η ^ 2 * vecNorm2 g ^ 2 := by
  simp only [vecNorm2_sq, vecNorm2Sq, Finset.mul_sum]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Contraction of one exact gradient step for `0 ≤ η ≤ 1/L` (Appendix A.4):
for `x ∈ X`,

  `‖x - η gradF(x) - x⋆‖₂² ≤ (1 - μ η) ‖x - x⋆‖₂²`.

The term `-2 η (1 - η L) (F(x) - F(x⋆))` of Appendix A.4 is nonpositive and is
dropped. -/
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
  have h1 := mul_le_mul_of_nonneg_left
    (inner_grad_ge_of_strongly_convex F gradF X xstar μ hSC hxstar x hx) hη0
  have h2 := mul_le_mul_of_nonneg_left
    (grad_sq_le_of_smooth F gradF xstar L hL hSM hmin x) (sq_nonneg η)
  have hηL' : η * L ≤ 1 := (le_div_iff₀ hL).mp hηL
  have hdrop : 0 ≤ η * (1 - η * L) * (F x - F xstar) :=
    mul_nonneg (mul_nonneg hη0 (sub_nonneg.mpr hηL')) (sub_nonneg.mpr (hmin x))
  rw [gradient_step_sq_dist_eq]
  linarith

/-! ## Young's inequality and the perturbed recursion -/

/-- Young's inequality in the 2-norm with parameter `χ > 0`:
`‖x + y‖₂² ≤ (1 + χ) ‖x‖₂² + (1 + χ⁻¹) ‖y‖₂²`. Appendix A.4 applies it to
`Φ_h(x̂_h) - x⋆` and `e_h`. -/
theorem young_sq_vec {n : ℕ} (x y : Fin n → ℝ) (χ : ℝ) (hχ : 0 < χ) :
    vecNorm2 (fun i => x i + y i) ^ 2 ≤
      (1 + χ) * vecNorm2 x ^ 2 + (1 + χ⁻¹) * vecNorm2 y ^ 2 := by
  simp only [vecNorm2_sq, vecNorm2Sq, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have hsq : 0 ≤ χ⁻¹ * (χ * x i - y i) ^ 2 :=
    mul_nonneg (inv_pos.mpr hχ).le (sq_nonneg _)
  have heq : χ⁻¹ * (χ * x i - y i) ^ 2 =
      χ * x i ^ 2 - 2 * (x i * y i) + χ⁻¹ * y i ^ 2 := by
    field_simp
    ring
  linarith

/-- Unrolling of the perturbed recursion (Appendix A.4): for `0 ≤ q < 1`, the
inequality `r_{h+1} ≤ q r_h + C` for `h < M` implies
`r_M ≤ q^M r_0 + (1 - q^M)/(1 - q) C`. With `q = ω` this is the form of
Eq. (15), since `C/(1 - ω) = R_χ²`. -/
theorem global_convergence_upto (r : ℕ → ℝ) (q C : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1)
    (M : ℕ) (hrec : ∀ h, h < M → r (h + 1) ≤ q * r h + C) :
    r M ≤ q ^ M * r 0 + (1 - q ^ M) / (1 - q) * C := by
  have hq : 1 - q ≠ 0 := (sub_pos.mpr hq1).ne'
  induction M with
  | zero => simp
  | succ M ih =>
      have hM := mul_le_mul_of_nonneg_left
        (ih fun h hh => hrec h (Nat.lt_succ_of_lt hh)) hq0
      calc
        r (M + 1) ≤ q * r M + C := hrec M (Nat.lt_succ_self M)
        _ ≤ q * (q ^ M * r 0 + (1 - q ^ M) / (1 - q) * C) + C := by linarith
        _ = q ^ (M + 1) * r 0 + (1 - q ^ (M + 1)) / (1 - q) * C := by
              field_simp
              ring

/-! ## The quantities of Eq. (15) -/

/-- `ν_s = η σ_F² (1 - (1 - μ_F η)^s) / (μ_F b)` of Theorem 5.8, the variance
term accumulated over one exact block of `s` inner steps. -/
noncomputable def paperVarianceNeighborhood
    (μ η σg2 : ℝ) (batch s : ℕ) : ℝ :=
  η * σg2 * (1 - (1 - μ * η) ^ s) / (μ * batch)

/-- Right-hand side of Eq. (15). With `a = (1 - μ_F η)^s` and
`ω = (1 + χ) a` (`q` below), it is `ω^M ‖x̂_0 - x⋆‖₂² + (1 - ω^M) R_χ²`, where
`R_χ² = ((1 + χ) ν_s + (1 + χ⁻¹) ρ²)/(1 - ω)`. -/
noncomputable def paperGlobalDistanceBound {n : ℕ}
    (x0 xstar : Fin n → ℝ) (μ η σg2 χ ρ : ℝ)
    (batch s M : ℕ) : ℝ :=
  let a := (1 - μ * η) ^ s
  let q := (1 + χ) * a
  q ^ M * vecNorm2 (fun i => x0 i - xstar i) ^ 2
    + (1 - q ^ M) / (1 - q) *
        ((1 + χ) * paperVarianceNeighborhood μ η σg2 batch s
          + (1 + χ⁻¹) * ρ ^ 2)

end SStep.CASGD
