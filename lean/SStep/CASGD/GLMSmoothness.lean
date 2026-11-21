-- SStep/CASGD/GLMSmoothness.lean

import SStep.CASGD.OptimizationModel
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Shift
import SStep.CASGD.LocalModel

/-!
# Assumption 5.5 in its stated form implies the first-order hypotheses of Theorem 5.8

`OptimizationModel` proves Theorem 5.8 from two first-order inequalities on a
pair `(F, gradF)`: `FirstOrderStronglyConvexOn F gradF X μ` and
`FirstOrderSmooth F gradF L`. Assumption 5.5 states instead that
`F(x) = m⁻¹ ∑_i ℓ(a_i x, y_i)` is `μ_F`-strongly convex on
`X_R = {x : ‖x‖₂ ≤ R}` and `L_F`-smooth on `ℝⁿ`, with `x⋆` in the interior of
`X_R`, and Appendix A.4 states that Assumptions 5.1 and 5.2 supply the
smoothness with `L_F ≤ L_σ`. This module derives the first-order inequalities
from these statements. `gradF` is tied to `F` by the condition that
`⟨gradF(x), h⟩` is the derivative of `t ↦ F(x + t h)` at `t = 0` for all `x`
and `h`.

## Main results

* `descent_of_lipschitz_deriv`: a function of one real variable whose
  derivative is `L`-Lipschitz satisfies
  `g(r') ≤ g(r) + g'(r) (r' - r) + (L/2) (r' - r)²`.
* `firstOrderSmooth_of_lipschitz_gradient`: an `L`-Lipschitz gradient implies
  `FirstOrderSmooth F gradF L`.
* `firstOrderStronglyConvexOn_of_strongly_convex`: `μ`-strong convexity on `X`
  in its defining form implies `FirstOrderStronglyConvexOn F gradF X μ`.
* `glmObjective_hasDerivAt_line`: `glmGradient` is the gradient of
  `glmObjective` along every line, when `δ = -∂ℓ/∂r`.
* `glmGradient_lipschitz`, `glmGradient_lipschitz_of_row_norm_le`: under
  Assumption 5.2, `‖∇F(x) - ∇F(x')‖₂ ≤ m⁻¹ L_σ c² ‖x - x'‖₂` when
  `‖A‖₂ ≤ c`, and `≤ L_σ ‖x - x'‖₂` under Assumption 5.1.
* `glm_firstOrderSmooth`, `glm_firstOrderSmooth_of_row_norm_le`: the GLM
  objective satisfies `FirstOrderSmooth` with the constants `m⁻¹ L_σ c²` and
  `L_σ` respectively.
* `exists_mem_ball_ne_of_norm_lt`: if `‖x⋆‖₂ < R` and `n ≥ 1`, then `X_R`
  contains a point other than `x⋆`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## The descent inequality -/

/-- **Descent inequality in one variable.** Let `g : ℝ → ℝ` have derivative
`g'` at every point, with `|g'(r) - g'(r')| ≤ L |r - r'|` for all `r`, `r'`.
Then for all `r`, `r'`,

  `g(r') ≤ g(r) + g'(r) (r' - r) + (L/2) (r' - r)²`. -/
theorem descent_of_lipschitz_deriv (g g' : ℝ → ℝ) (L : ℝ)
    (hg : ∀ r, HasDerivAt g (g' r) r)
    (hL : ∀ r r', |g' r - g' r'| ≤ L * |r - r'|) (r r' : ℝ) :
    g r' ≤ g r + g' r * (r' - r) + (L / 2) * (r' - r) ^ 2 := by
  obtain ⟨h, rfl⟩ : ∃ h, r' = r + h := ⟨r' - r, by ring⟩
  let φ : ℝ → ℝ := fun t => g (r + t * h) - g r - t * h * g' r - (L / 2) * t ^ 2 * h ^ 2
  have hφ : ∀ t, HasDerivAt φ (g' (r + t * h) * h - h * g' r - L * t * h ^ 2) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => r + t * h) h t := by
      simpa using ((hasDerivAt_id t).mul_const h).const_add r
    have h2 : HasDerivAt (fun t : ℝ => t * h * g' r) (h * g' r) t := by
      simpa [mul_assoc] using (hasDerivAt_id t).mul_const (h * g' r)
    have h3 : HasDerivAt (fun t : ℝ => (L / 2) * t ^ 2 * h ^ 2) (L * t * h ^ 2) t := by
      convert ((hasDerivAt_pow 2 t).const_mul (L / 2)).mul_const (h ^ 2) using 1
      push_cast
      ring
    exact ((((hg (r + t * h)).comp t h1).sub_const (g r)).sub h2).sub h3
  have hanti : AntitoneOn φ (Set.Ici 0) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ici 0)
    · exact fun t _ => (hφ t).continuousAt.continuousWithinAt
    · exact fun t _ => (hφ t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Ici, Set.mem_Ioi] at ht
      rw [(hφ t).deriv]
      have hlip := hL (r + t * h) r
      rw [add_sub_cancel_left, abs_mul, abs_of_pos ht] at hlip
      have hmul : (g' (r + t * h) - g' r) * h ≤ L * (t * |h|) * |h| :=
        (le_abs_self _).trans <| (abs_mul _ _).le.trans <|
          mul_le_mul_of_nonneg_right hlip (abs_nonneg h)
      have hsq : L * (t * |h|) * |h| = L * t * h ^ 2 := by rw [← sq_abs h]; ring
      linarith
  have h01 := hanti (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr zero_le_one) zero_le_one
  simp only [φ, one_mul, zero_mul, add_zero, sub_self, one_pow, mul_one, ne_eq,
    OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero] at h01
  rw [add_sub_cancel_left]
  linarith

/-- **An `L`-Lipschitz gradient implies the first-order upper bound**
(Assumption 5.5, smoothness on `ℝⁿ`). Hypotheses on the pair `(F, gradF)`:

* `hderiv`: for all `x` and `h`, the function `t ↦ F(x + t h)` has derivative
  `⟨gradF(x), h⟩` at `t = 0`;
* `hlip`: `‖gradF(x) - gradF(x')‖₂ ≤ L ‖x - x'‖₂` for all `x`, `x'`.

Then `F(y) ≤ F(x) + ⟨gradF(x), y - x⟩ + (L/2) ‖y - x‖₂²` for all `x`, `y`. -/
theorem firstOrderSmooth_of_lipschitz_gradient {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ) (L : ℝ)
    (hderiv : ∀ x h : Fin n → ℝ,
      HasDerivAt (fun t : ℝ => F (fun k => x k + t * h k)) (∑ k, gradF x k * h k) 0)
    (hlip : ∀ x x' : Fin n → ℝ,
      vecNorm2 (fun k => gradF x k - gradF x' k) ≤ L * vecNorm2 (fun k => x k - x' k)) :
    FirstOrderSmooth F gradF L := by
  intro x y
  set h : Fin n → ℝ := fun k => y k - x k with hh
  have hg : ∀ t : ℝ, HasDerivAt (fun t : ℝ => F (fun k => x k + t * h k))
      (∑ k, gradF (fun k => x k + t * h k) k * h k) t := by
    intro t
    have h0 := hderiv (fun k => x k + t * h k) h
    rw [← sub_self t] at h0
    convert h0.comp_sub_const t t using 3
    funext k
    ring
  have hL : ∀ t t' : ℝ,
      |∑ k, gradF (fun k => x k + t * h k) k * h k
          - ∑ k, gradF (fun k => x k + t' * h k) k * h k|
        ≤ L * vecNorm2 h ^ 2 * |t - t'| := by
    intro t t'
    rw [← Finset.sum_sub_distrib]
    simp only [← sub_mul]
    refine (abs_vecInnerProduct_le_vecNorm2_mul _ h).trans ?_
    have hd := hlip (fun k => x k + t * h k) (fun k => x k + t' * h k)
    have hsm : (fun k => x k + t * h k - (x k + t' * h k)) = fun k => (t - t') * h k := by
      funext k
      ring
    rw [hsm, vecNorm2_smul] at hd
    calc
      _ ≤ L * (|t - t'| * vecNorm2 h) * vecNorm2 h :=
        mul_le_mul_of_nonneg_right hd (vecNorm2_nonneg h)
      _ = L * vecNorm2 h ^ 2 * |t - t'| := by ring
  have hdesc := descent_of_lipschitz_deriv _ _ _ hg hL 0 1
  simp only [zero_mul, add_zero, one_mul, sub_zero, one_pow, mul_one, hh,
    add_sub_cancel] at hdesc
  linarith

/-- **Strong convexity implies its first-order form** (Assumption 5.5, strong
convexity on `X_R`). Hypotheses on the pair `(F, gradF)` and the set `X`:

* `hsc`: for `x, y ∈ X` and `t ∈ [0, 1]`,
  `F(x + t (y - x)) ≤ (1 - t) F(x) + t F(y) - (μ/2) t (1 - t) ‖y - x‖₂²`,
  the defining inequality of `μ`-strong convexity of `F` on a convex set `X`
  such as `X_R` (convexity of `X` is not a hypothesis);
* `hderiv`: for `x ∈ X` and all `h`, the function `t ↦ F(x + t h)` has
  derivative `⟨gradF(x), h⟩` at `t = 0`.

Then `F(x) + ⟨gradF(x), y - x⟩ + (μ/2) ‖y - x‖₂² ≤ F(y)` for `x, y ∈ X`. -/
theorem firstOrderStronglyConvexOn_of_strongly_convex {n : ℕ}
    (F : (Fin n → ℝ) → ℝ) (gradF : (Fin n → ℝ) → Fin n → ℝ)
    (X : Set (Fin n → ℝ)) (μ : ℝ)
    (hsc : ∀ x ∈ X, ∀ y ∈ X, ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      F (fun k => x k + t * (y k - x k)) ≤
        (1 - t) * F x + t * F y
          - (μ / 2) * t * (1 - t) * vecNorm2 (fun k => y k - x k) ^ 2)
    (hderiv : ∀ x ∈ X, ∀ h : Fin n → ℝ,
      HasDerivAt (fun t : ℝ => F (fun k => x k + t * h k)) (∑ k, gradF x k * h k) 0) :
    FirstOrderStronglyConvexOn F gradF X μ := by
  intro x hx y hy
  set N : ℝ := vecNorm2 (fun k => y k - x k) ^ 2
  have hslope := (hderiv x hx (fun k => y k - x k)).tendsto_slope_zero_right
  have hrhs : Filter.Tendsto (fun t : ℝ => F y - F x - (μ / 2) * (1 - t) * N)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds (F y - F x - (μ / 2) * (1 - 0) * N)) :=
    (Continuous.tendsto (by fun_prop) 0).mono_left nhdsWithin_le_nhds
  have hle := le_of_tendsto_of_tendsto hslope hrhs <| by
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with t ht
    have h1 := hsc x hx y hy t ht.1.le ht.2.le
    simp only [zero_add, zero_mul, add_zero, smul_eq_mul]
    rw [inv_mul_le_iff₀ ht.1]
    linarith
  rw [sub_zero, mul_one] at hle
  linarith

/-! ## The GLM objective -/

/-- `⟨∇F(x), h⟩ = -m⁻¹ ∑_i δ(a_i x, y_i) (a_i h)`. -/
private theorem glmGradient_inner {m n : ℕ} (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ)
    (yv : Fin m → ℝ) (x h : Fin n → ℝ) :
    ∑ k, glmGradient δ A yv x k * h k =
      (m : ℝ)⁻¹ * ∑ i, -(δ (rectMatMulVec A x i) (yv i)) * rectMatMulVec A h i := by
  simp only [glmGradient, glmSampleGradient, rectMatMulVec, Finset.mul_sum,
    Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring

/-- **`glmGradient` is the gradient of `glmObjective` along every line.**
Hypothesis: `δ = -∂ℓ/∂r`, that is, `r ↦ ℓ(r, y)` has derivative `-δ(r, y)` at
every `r`, for every label `y_i` of the problem (the residual of Assumption 5.2). Then
`t ↦ F(x + t h)` has derivative `⟨∇F(x), h⟩` at `t = 0`, where
`F(x) = m⁻¹ ∑_i ℓ(a_i x, y_i)` and `∇F(x) = -m⁻¹ Aᵀ δ(A x, y)`. -/
theorem glmObjective_hasDerivAt_line {m n : ℕ} (ℓ δ : ℝ → ℝ → ℝ)
    (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ)
    (hℓ : ∀ i r, HasDerivAt (fun r => ℓ r (yv i)) (-(δ r (yv i))) r)
    (x h : Fin n → ℝ) :
    HasDerivAt (fun t : ℝ => glmObjective ℓ A yv (fun k => x k + t * h k))
      (∑ k, glmGradient δ A yv x k * h k) 0 := by
  have hmargin : ∀ (i : Fin m) (t : ℝ), ∑ k, A i k * (x k + t * h k) =
      rectMatMulVec A x i + t * rectMatMulVec A h i := by
    intro i t
    simp only [rectMatMulVec, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hi : ∀ i : Fin m,
      HasDerivAt (fun t : ℝ => ℓ (rectMatMulVec A x i + t * rectMatMulVec A h i) (yv i))
        (-(δ (rectMatMulVec A x i) (yv i)) * rectMatMulVec A h i) 0 := by
    intro i
    have h1 : HasDerivAt (fun t : ℝ => rectMatMulVec A x i + t * rectMatMulVec A h i)
        (rectMatMulVec A h i) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (rectMatMulVec A h i)).const_add
        (rectMatMulVec A x i)
    have h2 := hℓ i (rectMatMulVec A x i + 0 * rectMatMulVec A h i)
    simpa using h2.comp 0 h1
  rw [glmGradient_inner]
  simp only [glmObjective, hmargin]
  exact (HasDerivAt.fun_sum fun i _ => hi i).const_mul _

/-- **Lipschitz gradient of the GLM objective** (Appendix A.4; Assumption 5.2
and a bound on `‖A‖₂`). Hypotheses: `L_σ ≥ 0`,
`|δ(r, y_i) - δ(r', y_i)| ≤ L_σ |r - r'|` for every label `y_i` of the problem
and all `r`, `r'`, and `‖A h‖₂ ≤ c ‖h‖₂` for all `h`. Then, for
`∇F(x) = -m⁻¹ Aᵀ δ(A x, y)`,

  `‖∇F(x) - ∇F(x')‖₂ ≤ m⁻¹ L_σ c² ‖x - x'‖₂`. -/
theorem glmGradient_lipschitz {m n : ℕ} (δ : ℝ → ℝ → ℝ) (Lσ c : ℝ) (hLσ : 0 ≤ Lσ)
    (A : Fin m → Fin n → ℝ) (hA : rectOpNorm2Le A c) (yv : Fin m → ℝ)
    (hδ : ∀ i r r', |δ r (yv i) - δ r' (yv i)| ≤ Lσ * |r - r'|)
    (x x' : Fin n → ℝ) :
    vecNorm2 (fun k => glmGradient δ A yv x k - glmGradient δ A yv x' k) ≤
      (m : ℝ)⁻¹ * Lσ * c ^ 2 * vecNorm2 (fun k => x k - x' k) := by
  set g : Fin n → ℝ := fun k => glmGradient δ A yv x k - glmGradient δ A yv x' k
  set d : Fin n → ℝ := fun k => x k - x' k
  set e : Fin m → ℝ :=
    fun i => δ (rectMatMulVec A x i) (yv i) - δ (rectMatMulVec A x' i) (yv i)
  have hm : 0 ≤ (m : ℝ)⁻¹ := inv_nonneg.mpr (Nat.cast_nonneg m)
  have hAd : ∀ i, rectMatMulVec A d i = rectMatMulVec A x i - rectMatMulVec A x' i := by
    intro i
    simp [rectMatMulVec, d, mul_sub, Finset.sum_sub_distrib]
  have he : vecNorm2 e ≤ Lσ * (c * vecNorm2 d) := by
    calc
      vecNorm2 e ≤ vecNorm2 (fun i => Lσ * |rectMatMulVec A d i|) :=
        vecNorm2_le_of_abs_le _ _ fun i => by rw [hAd]; exact hδ _ _ _
      _ = Lσ * vecNorm2 (rectMatMulVec A d) := by
        rw [vecNorm2_smul, abs_of_nonneg hLσ, vecNorm2_abs]
      _ ≤ Lσ * (c * vecNorm2 d) := mul_le_mul_of_nonneg_left (hA d) hLσ
  have hgg : vecNorm2 g * vecNorm2 g ≤
      (m : ℝ)⁻¹ * Lσ * c ^ 2 * vecNorm2 d * vecNorm2 g := by
    have hinner : vecNorm2 g * vecNorm2 g =
        (m : ℝ)⁻¹ * -∑ i, e i * rectMatMulVec A g i := by
      rw [← sq, vecNorm2_sq, vecNorm2Sq, ← Finset.sum_neg_distrib]
      have hsplit : ∑ k, g k ^ 2 = ∑ k, glmGradient δ A yv x k * g k
          - ∑ k, glmGradient δ A yv x' k * g k := by
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun k _ => by simp only [g]; ring
      rw [hsplit, glmGradient_inner, glmGradient_inner, ← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by simp only [e]; ring
    have hcs : -∑ i, e i * rectMatMulVec A g i ≤
        Lσ * (c * vecNorm2 d) * (c * vecNorm2 g) :=
      (neg_le_abs _).trans <| (abs_vecInnerProduct_le_vecNorm2_mul _ _).trans <|
        mul_le_mul he (hA g) (vecNorm2_nonneg _) ((vecNorm2_nonneg e).trans he)
    rw [hinner]
    calc
      _ ≤ (m : ℝ)⁻¹ * (Lσ * (c * vecNorm2 d) * (c * vecNorm2 g)) :=
        mul_le_mul_of_nonneg_left hcs hm
      _ = _ := by ring
  rcases (vecNorm2_nonneg g).eq_or_lt with h0 | hpos
  · rw [← h0]
    exact mul_nonneg (mul_nonneg (mul_nonneg hm hLσ) (sq_nonneg c)) (vecNorm2_nonneg d)
  · exact le_of_mul_le_mul_right hgg hpos

/-- **GLM smoothness in first-order form** (Appendix A.4: Assumption 5.2
supplies the smoothness of Assumption 5.5). Hypotheses: `δ = -∂ℓ/∂r`,
`|δ(r, y) - δ(r', y)| ≤ L_σ |r - r'|`, and `‖A h‖₂ ≤ c ‖h‖₂` for all `h`.
Then the GLM objective and its gradient satisfy
`FirstOrderSmooth` with `L_F = m⁻¹ L_σ c²`. -/
theorem glm_firstOrderSmooth {m n : ℕ} (ℓ δ : ℝ → ℝ → ℝ) (Lσ c : ℝ) (hLσ : 0 ≤ Lσ)
    (A : Fin m → Fin n → ℝ) (hA : rectOpNorm2Le A c) (yv : Fin m → ℝ)
    (hℓ : ∀ i r, HasDerivAt (fun r => ℓ r (yv i)) (-(δ r (yv i))) r)
    (hδ : ∀ i r r', |δ r (yv i) - δ r' (yv i)| ≤ Lσ * |r - r'|) :
    FirstOrderSmooth (glmObjective ℓ A yv) (glmGradient δ A yv)
      ((m : ℝ)⁻¹ * Lσ * c ^ 2) :=
  firstOrderSmooth_of_lipschitz_gradient _ _ _
    (glmObjective_hasDerivAt_line ℓ δ A yv hℓ)
    (glmGradient_lipschitz δ Lσ c hLσ A hA yv hδ)

/-- `m⁻¹ L (√m)² = L` for `m ≥ 1`. -/
private theorem inv_mul_mul_sqrt_sq {m : ℕ} (hm : 0 < m) (L : ℝ) :
    (m : ℝ)⁻¹ * L * Real.sqrt m ^ 2 = L := by
  rw [Real.sq_sqrt (Nat.cast_nonneg m)]
  field_simp

/-- **Lipschitz gradient of the GLM objective under Assumptions 5.1 and 5.2**
(Appendix A.4). If every row of `A` has 2-norm at most `1`, `m ≥ 1`, and
`|δ(r, y) - δ(r', y)| ≤ L_σ |r - r'|`, then
`‖∇F(x) - ∇F(x')‖₂ ≤ L_σ ‖x - x'‖₂`. -/
theorem glmGradient_lipschitz_of_row_norm_le {m n : ℕ} (hm : 0 < m)
    (δ : ℝ → ℝ → ℝ) (Lσ : ℝ) (hLσ : 0 ≤ Lσ)
    (A : Fin m → Fin n → ℝ) (hrow : ∀ i, vecNorm2 (A i) ≤ 1) (yv : Fin m → ℝ)
    (hδ : ∀ i r r', |δ r (yv i) - δ r' (yv i)| ≤ Lσ * |r - r'|)
    (x x' : Fin n → ℝ) :
    vecNorm2 (fun k => glmGradient δ A yv x k - glmGradient δ A yv x' k) ≤
      Lσ * vecNorm2 (fun k => x k - x' k) := by
  have h := glmGradient_lipschitz δ Lσ _ hLσ A
    (rectOpNorm2Le_sqrt_card_of_row_norm_le A hrow) yv hδ x x'
  rwa [inv_mul_mul_sqrt_sq hm] at h

/-- **GLM smoothness with `L_F ≤ L_σ`** (Appendix A.4: Assumptions 5.1 and 5.2
supply the smoothness of Assumption 5.5). If every row of `A` has 2-norm at
most `1`, `m ≥ 1`, `δ = -∂ℓ/∂r`, and `|δ(r, y) - δ(r', y)| ≤ L_σ |r - r'|`,
then the GLM objective and its gradient satisfy `FirstOrderSmooth` with
`L_F = L_σ`. -/
theorem glm_firstOrderSmooth_of_row_norm_le {m n : ℕ} (hm : 0 < m)
    (ℓ δ : ℝ → ℝ → ℝ) (Lσ : ℝ) (hLσ : 0 ≤ Lσ)
    (A : Fin m → Fin n → ℝ) (hrow : ∀ i, vecNorm2 (A i) ≤ 1) (yv : Fin m → ℝ)
    (hℓ : ∀ i r, HasDerivAt (fun r => ℓ r (yv i)) (-(δ r (yv i))) r)
    (hδ : ∀ i r r', |δ r (yv i) - δ r' (yv i)| ≤ Lσ * |r - r'|) :
    FirstOrderSmooth (glmObjective ℓ A yv) (glmGradient δ A yv) Lσ := by
  have h := glm_firstOrderSmooth ℓ δ Lσ _ hLσ A
    (rectOpNorm2Le_sqrt_card_of_row_norm_le A hrow) yv hℓ hδ
  rwa [inv_mul_mul_sqrt_sq hm] at h

/-! ## The region `X_R` -/

/-- **`X_R` contains a point other than an interior point** (Assumption 5.5).
If `‖x⋆‖₂ < R` and `n ≥ 1`, then `X_R = {x : ‖x‖₂ ≤ R}` contains a point
`y ≠ x⋆`. This is the hypothesis `hX2` of
`casgd_paper_global_finite_horizon_of_optimization_model` for `X = X_R`. -/
theorem exists_mem_ball_ne_of_norm_lt {n : ℕ} (hn : 0 < n) (R : ℝ)
    (xstar : Fin n → ℝ) (hxstar : vecNorm2 xstar < R) :
    ∃ y ∈ {x : Fin n → ℝ | vecNorm2 x ≤ R}, y ≠ xstar := by
  set ε : ℝ := R - vecNorm2 xstar
  have hεpos : 0 < ε := sub_pos.mpr hxstar
  let j : Fin n := ⟨0, hn⟩
  let u : Fin n → ℝ := fun k => if k = j then ε else 0
  have hu : vecNorm2 u = ε := by
    simp [vecNorm2, vecNorm2Sq, u, ite_pow, abs_of_pos hεpos, Real.sqrt_sq_eq_abs]
  refine ⟨fun k => xstar k + u k, ?_, fun hy => ?_⟩
  · have := vecNorm2_add_le xstar u
    simp only [Set.mem_setOf_eq]
    linarith
  · have := congrFun hy j
    simp [u] at this
    exact hεpos.ne' this

end SStep.CASGD
