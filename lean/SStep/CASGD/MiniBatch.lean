-- SStep/CASGD/MiniBatch.lean

import SStep.CASGD.SamplingModel
import SStep.CASGD.LocalModel

/-!
# The mini-batch gradient of the GLM and the exact CA-SGD block

Assumption 5.5 states three properties of the optimization model that
`casgd_paper_global_finite_horizon_uniform_sampling` (Theorem 5.8) takes as
hypotheses on a single draw or uses in the form of its block map: the
mini-batch gradient `∇F_I` is unbiased, `E‖∇F_I(x) - ∇F(x)‖₂² ≤ σ_F²/b`, and the
exact CA-SGD block with parameter `s` is the composition of `s` mini-batch SGD
steps with `η = b α`. This module derives the three properties for the GLM of
`LocalModel` (`glmSampleGradient`, `glmGradient`, `glmBatchGradient`). A draw is
a mini-batch `I : Fin b → Fin m` of `b` independent uniform row indices
(sampling with replacement).

## Main results

* `glmBatchGradient_unbiased`: `E_I ∇F_I(x) = ∇F(x)`.
* `glmBatchGradient_variance`: `E_I ‖∇F_I(x) - ∇F(x)‖₂²` equals `1/b` times the
  per-sample variance `glmSampleVariance`; `glmBatchGradient_variance_le` is the
  resulting bound `σ_F²/b`, the form of `hdrawVar` in Theorem 5.8.
* `glmSampleVariance_le_sq_of_bounded_residual`: under Assumption 5.1
  (`‖a_i‖₂ ≤ 1`) and the residual bound of Assumption 5.2 (`|δ| ≤ D_δ` at the
  margins `a_i x`), the per-sample variance is at most `D_δ²`.
* `OuterIteration.xin` and the lemmas `OuterIteration.IsExact.*`: the exact
  inner loop of Appendix A.1 (`OuterIteration.IsExact`) is the mini-batch SGD
  recursion on the blocks of `b` rows; the corrected margin of a row is its
  margin at the current inner iterate.
* `stochasticBlockState_glmBatchGradient_eq_xin`,
  `stochasticBlockState_glmBatchGradient_eq_xs`: on a sample path, the block map
  of Theorem 5.8 with `gstoch = glmBatchGradient` and `η = b α` produces the
  inner iterates and the exact iterate `x⁽ˢ⁾` of an exact outer iteration whose
  block consists of the sampled rows.
* `OuterIteration.exists_isExact`: every choice of block, labels, starting
  iterate, step size, and residual admits an exact inner loop and iterate.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## Unbiasedness of the mini-batch gradient -/

/-- The uniform average of a finite sum is the sum of the uniform averages. -/
theorem finiteUniformExpectation_sum (Ω : Type) [Fintype Ω] [Nonempty Ω]
    {ι : Type} (S : Finset ι) (X : ι → Ω → ℝ) :
    finiteUniformExpectation Ω (fun ω => ∑ t ∈ S, X t ω) =
      ∑ t ∈ S, finiteUniformExpectation Ω (X t) := by
  unfold finiteUniformExpectation
  rw [Finset.sum_comm, Finset.mul_sum]

/-- Unbiasedness of the mini-batch gradient (Assumption 5.5): for a mini-batch
`I` of `b ≥ 1` independent uniform row indices, `E_I ∇F_I(x) = ∇F(x)`
componentwise, for every `x`. -/
theorem glmBatchGradient_unbiased {m n : ℕ} [NeZero m] (δ : ℝ → ℝ → ℝ)
    (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ) {b : ℕ} (hb : 0 < b)
    (x : Fin n → ℝ) (k : Fin n) :
    finiteUniformExpectation (Fin b → Fin m)
        (fun I => glmBatchGradient δ A yv b x I k) =
      glmGradient δ A yv x k := by
  have hb' : (b : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hb.ne'
  have hcoord : ∀ t : Fin b,
      finiteUniformExpectation (Fin b → Fin m)
          (fun I => glmSampleGradient δ A yv (I t) x k) =
        glmGradient δ A yv x k := by
    intro t
    rw [finiteUniformExpectation_pi_coordinate (Fin b) (Fin m) t
      (fun i => glmSampleGradient δ A yv i x k)]
    simp [finiteUniformExpectation, glmGradient]
  simp only [glmBatchGradient]
  rw [finiteUniformExpectation_const_mul, finiteUniformExpectation_sum,
    Finset.sum_congr rfl (fun t _ => hcoord t), Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, ← mul_assoc, inv_mul_cancel₀ hb', one_mul]

/-! ## The exact inner loop as mini-batch SGD steps -/

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

/-- Inner iterate before inner step `j` of the exact outer iteration:
`x_j = x + α ∑_{i : i / b < j} d_i Y_iᵀ`, the starting iterate updated with the
residuals of the blocks `0, …, j - 1`. -/
def xin (j : ℕ) : Fin n → ℝ :=
  fun k => D.x k + D.α * ∑ i : Fin (s * b), if (i : ℕ) / b < j then D.Y i k * D.d i else 0

/-- The inner iterate before inner step `0` is the starting iterate. -/
theorem xin_zero : D.xin 0 = D.x := by
  funext k
  simp [xin]

private theorem xin_last_aux (k : Fin n) : D.xin s k = D.x k + D.α * D.Ytd k := by
  unfold xin Ytd
  congr 2
  refine Finset.sum_congr rfl (fun i _ => if_pos ?_)
  exact Nat.div_lt_of_lt_mul (lt_of_lt_of_eq i.2 (Nat.mul_comm s b))

private theorem margin_xin_aux (i : Fin (s * b)) :
    ∑ k : Fin n, D.Y i k * D.xin ((i : ℕ) / b) k =
      D.r i + D.α * ∑ j : Fin (s * b), D.G_L i j * D.d j := by
  simp only [xin, r, G_L, G, strictBlockLower, mul_add, Finset.sum_add_distrib]
  congr 1
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  split_ifs
  · rw [Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun k _ => by ring)
  · simp

private theorem xin_succ_aux (j : ℕ) (k : Fin n) :
    D.xin (j + 1) k =
      D.xin j k + D.α * ∑ i : Fin (s * b), if (i : ℕ) / b = j then D.Y i k * D.d i else 0 := by
  unfold xin
  rw [add_assoc, ← mul_add, ← Finset.sum_add_distrib]
  congr 2
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rcases Nat.lt_trichotomy ((i : ℕ) / b) j with h | h | h
  · simp [h, Nat.lt_succ_of_lt h, h.ne]
  · simp [h]
  · simp [Nat.not_lt.mpr h.le, h.ne', Nat.not_lt.mpr (Nat.succ_le_of_lt h)]

namespace IsExact

variable {D}

/-- The inner iterate after the `s` inner steps is the exact iterate `x⁽ˢ⁾`. -/
theorem xin_last (hD : D.IsExact) : D.xin s = D.xs :=
  funext fun k => (D.xin_last_aux k).trans (hD.update k).symm

/-- Residual correction (Appendix A.1): the corrected margin `z_i = (r + α G_L d)_i`
of a row `i` of inner step `j = i / b` is the margin `Y_i x_j` of that row at the
inner iterate `x_j`. -/
theorem margin_eq_xin (hD : D.IsExact) (i : Fin (s * b)) :
    D.z i = ∑ k : Fin n, D.Y i k * D.xin ((i : ℕ) / b) k :=
  (hD.margin i).trans (D.margin_xin_aux i).symm

/-- The exact residual of a row `i` of inner step `j = i / b` is the residual at
the inner iterate `x_j`: `d_i = δ(Y_i x_j, y_i)`. -/
theorem residual_eq_xin (hD : D.IsExact) (i : Fin (s * b)) :
    D.d i = D.δ (∑ k : Fin n, D.Y i k * D.xin ((i : ℕ) / b) k) (D.y i) := by
  rw [← hD.margin_eq_xin i]
  exact hD.residual i

/-- One inner step of the exact outer iteration is one mini-batch SGD step on
block `j`: `x_{j+1} = x_j + α ∑_{i : i / b = j} δ(Y_i x_j, y_i) Y_iᵀ`. -/
theorem xin_succ (hD : D.IsExact) (j : ℕ) (k : Fin n) :
    D.xin (j + 1) k =
      D.xin j k + D.α * ∑ i : Fin (s * b),
        if (i : ℕ) / b = j then
          D.Y i k * D.δ (∑ k' : Fin n, D.Y i k' * D.xin j k') (D.y i)
        else 0 := by
  rw [D.xin_succ_aux j k]
  congr 2
  refine Finset.sum_congr rfl (fun i _ => ?_)
  split_ifs with h
  · rw [hD.residual_eq_xin i, h]
  · rfl

end IsExact

end OuterIteration

/-! ## The exact block on a sample path -/

/-- The rows of block `j < s` of `Fin (s * b)` are indexed by `Fin b` through
`i ↦ i % b`. -/
private theorem sum_block_eq (s : ℕ) {b : ℕ} (hb : 0 < b) {j : ℕ} (hj : j < s)
    (f : Fin b → ℝ) :
    (∑ i : Fin (s * b),
        if (i : ℕ) / b = j then f ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩ else 0) =
      ∑ t : Fin b, f t := by
  have hre :
      (∑ i : Fin (s * b),
          if (i : ℕ) / b = j then f ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩ else 0) =
        ∑ p : Fin s × Fin b, if (p.1 : ℕ) = j then f p.2 else 0 :=
    Fintype.sum_equiv finProdFinEquiv.symm _ _ (fun _ => rfl)
  rw [hre, Fintype.sum_prod_type, Finset.sum_eq_single ⟨j, hj⟩]
  · simp
  · intro q _ hq
    have hne : (q : ℕ) ≠ j := fun h => hq (Fin.ext h)
    simp [hne]
  · intro hj'
    exact absurd (Finset.mem_univ _) hj'

/-- The exact CA-SGD block is the composition of mini-batch SGD steps
(Assumption 5.5), on a sample path of mini-batches `Fin b → Fin m`.

Let `D` be an exact outer iteration (`hD`) with `α = η / b` and residual `δ`,
whose block consists of the rows sampled in outer iteration `h`: row `i` of the
block is row `I (i % b)` of `A`, with label `yv (I (i % b))`, where `I` is draw
number `h * s + i / b` of the sample path `ω` (`hY`, `hy`; these are
hypotheses). Let `X` be a random iterate with `X ω = D.x`. Then, for `t ≤ s`,
the random iterate after `t` steps `x ↦ x - η ∇F_I(x)` of block `h`, evaluated
at `ω`, is the inner iterate `D.xin t`.

The draws are read with `samplePathDraw`; for `(h + 1) * s ≤ T` all of them are
draws of the sample path. -/
theorem stochasticBlockState_glmBatchGradient_eq_xin {m n s b P T : ℕ} [NeZero m]
    (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ) (η : ℝ) (hb : 0 < b)
    (ω : SamplePath T (Fin b → Fin m)) (h : ℕ)
    (D : OuterIteration s b n P) (hD : D.IsExact) (hα : D.α = η / b) (hδ : D.δ = δ)
    (hY : ∀ i : Fin (s * b),
      D.Y i = A (samplePathDraw ω (h * s + (i : ℕ) / b) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩))
    (hy : ∀ i : Fin (s * b),
      D.y i = yv (samplePathDraw ω (h * s + (i : ℕ) / b) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩))
    (X : SamplePath T (Fin b → Fin m) → Fin n → ℝ) (hX : X ω = D.x) :
    ∀ t, t ≤ s →
      stochasticBlockState
          (fun t => sgdSampleStep η (glmBatchGradient δ A yv b) (h * s + t)) t X ω =
        D.xin t
  | 0, _ => hX.trans D.xin_zero.symm
  | t + 1, ht => by
      have ih := stochasticBlockState_glmBatchGradient_eq_xin δ A yv η hb ω h D hD hα hδ
        hY hy X hX t (Nat.le_of_succ_le ht)
      funext k
      show stochasticBlockState _ t X ω k
          - η * glmBatchGradient δ A yv b (stochasticBlockState _ t X ω)
              (samplePathDraw ω (h * s + t)) k = D.xin (t + 1) k
      rw [ih, hD.xin_succ t k]
      have hrows : ∀ i : Fin (s * b),
          (if (i : ℕ) / b = t then
              D.Y i k * D.δ (∑ k' : Fin n, D.Y i k' * D.xin t k') (D.y i)
            else 0) =
          if (i : ℕ) / b = t then
            A (samplePathDraw ω (h * s + t) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩) k
              * δ (∑ k' : Fin n,
                    A (samplePathDraw ω (h * s + t) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩) k'
                      * D.xin t k')
                  (yv (samplePathDraw ω (h * s + t) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩))
          else 0 := by
        intro i
        split_ifs with hi
        · rw [hY i, hy i, hδ, hi]
        · rfl
      rw [Finset.sum_congr rfl (fun i _ => hrows i),
        sum_block_eq s hb (Nat.lt_of_succ_le ht) (fun r : Fin b =>
          A (samplePathDraw ω (h * s + t) r) k
            * δ (∑ k' : Fin n, A (samplePathDraw ω (h * s + t) r) k' * D.xin t k')
                (yv (samplePathDraw ω (h * s + t) r))), hα]
      simp only [glmBatchGradient, glmSampleGradient, neg_mul, Finset.sum_neg_distrib]
      rw [Finset.sum_congr rfl (fun r _ => mul_comm _ _)]
      ring

/-- The block map of Theorem 5.8 for the GLM is the exact outer iteration: under
the hypotheses of `stochasticBlockState_glmBatchGradient_eq_xin`, the random
iterate after the `s` mini-batch SGD steps of block `h`, evaluated at `ω`, is
the exact iterate `x⁽ˢ⁾ = x + α Yᵀ d` of Algorithm 1. -/
theorem stochasticBlockState_glmBatchGradient_eq_xs {m n s b P T : ℕ} [NeZero m]
    (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ) (η : ℝ) (hb : 0 < b)
    (ω : SamplePath T (Fin b → Fin m)) (h : ℕ)
    (D : OuterIteration s b n P) (hD : D.IsExact) (hα : D.α = η / b) (hδ : D.δ = δ)
    (hY : ∀ i : Fin (s * b),
      D.Y i = A (samplePathDraw ω (h * s + (i : ℕ) / b) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩))
    (hy : ∀ i : Fin (s * b),
      D.y i = yv (samplePathDraw ω (h * s + (i : ℕ) / b) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩))
    (X : SamplePath T (Fin b → Fin m) → Fin n → ℝ) (hX : X ω = D.x) :
    stochasticBlockState
        (fun t => sgdSampleStep η (glmBatchGradient δ A yv b) (h * s + t)) s X ω =
      D.xs :=
  (stochasticBlockState_glmBatchGradient_eq_xin δ A yv η hb ω h D hD hα hδ hY hy X hX
    s le_rfl).trans hD.xin_last

/-! ## Variance of the mini-batch gradient -/

/-- Independence of two coordinates of a uniform product: for `j' ≠ j`, the
uniform average over `ι → Row` of `f (w j) * g (w j')` is the product of the
uniform averages of `f` and `g` over `Row`. -/
theorem finiteUniformExpectation_pi_coordinate_mul (ι : Type) [Fintype ι]
    [DecidableEq ι] (Row : Type) [Fintype Row] [Nonempty Row]
    {j j' : ι} (hj : j' ≠ j) (f g : Row → ℝ) :
    finiteUniformExpectation (ι → Row) (fun w => f (w j) * g (w j')) =
      finiteUniformExpectation Row f * finiteUniformExpectation Row g := by
  calc
    finiteUniformExpectation (ι → Row) (fun w => f (w j) * g (w j'))
        = finiteUniformExpectation (Row × ({i : ι // i ≠ j} → Row))
            (fun p => f p.1 * g (p.2 ⟨j', hj⟩)) :=
          finiteUniformExpectation_equiv (ι → Row)
            (Row × ({i : ι // i ≠ j} → Row)) (Equiv.funSplitAt j Row)
            (fun p => f p.1 * g (p.2 ⟨j', hj⟩))
    _ = finiteUniformExpectation Row
          (fun r => finiteUniformExpectation ({i : ι // i ≠ j} → Row)
            (fun q => f r * g (q ⟨j', hj⟩))) :=
          finiteUniformExpectation_product Row ({i : ι // i ≠ j} → Row)
            (fun p => f p.1 * g (p.2 ⟨j', hj⟩))
    _ = finiteUniformExpectation Row
          (fun r => finiteUniformExpectation Row g * f r) := by
          congr 1
          funext r
          rw [finiteUniformExpectation_const_mul,
            finiteUniformExpectation_pi_coordinate {i : ι // i ≠ j} Row ⟨j', hj⟩ g,
            mul_comm]
    _ = finiteUniformExpectation Row f * finiteUniformExpectation Row g := by
          rw [finiteUniformExpectation_const_mul, mul_comm]

/-- Second moment of a sum of independent centred draws: if `u` has uniform
average zero over `Row`, the uniform average over `ι → Row` of `(∑_t u (w t))²`
is `|ι|` times the uniform average of `u²`; the cross terms vanish. -/
private theorem finiteUniformExpectation_pi_sum_sq (ι : Type) [Fintype ι]
    [DecidableEq ι] (Row : Type) [Fintype Row] [Nonempty Row] (u : Row → ℝ)
    (hu : finiteUniformExpectation Row u = 0) :
    finiteUniformExpectation (ι → Row) (fun w => (∑ t : ι, u (w t)) ^ 2) =
      (Fintype.card ι : ℝ) * finiteUniformExpectation Row (fun r => u r ^ 2) := by
  have hterm : ∀ t t' : ι,
      finiteUniformExpectation (ι → Row) (fun w => u (w t) * u (w t')) =
        if t' = t then finiteUniformExpectation Row (fun r => u r ^ 2) else 0 := by
    intro t t'
    by_cases h : t' = t
    · subst h
      rw [if_pos rfl,
        ← finiteUniformExpectation_pi_coordinate ι Row t' (fun r => u r ^ 2)]
      simp only [sq]
    · rw [if_neg h, finiteUniformExpectation_pi_coordinate_mul ι Row h, hu, zero_mul]
  simp only [sq, Finset.sum_mul_sum]
  rw [finiteUniformExpectation_sum]
  simp only [finiteUniformExpectation_sum, hterm, Finset.sum_ite_eq', Finset.mem_univ,
    if_true, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, sq]

/-- Per-sample gradient variance of the GLM at `x`:
`m⁻¹ ∑_i ‖∇ℓ_i(x) - ∇F(x)‖₂²`. -/
noncomputable def glmSampleVariance {m n : ℕ} (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ)
    (yv : Fin m → ℝ) (x : Fin n → ℝ) : ℝ :=
  (m : ℝ)⁻¹ * ∑ i : Fin m,
    vecNorm2 (fun k => glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) ^ 2

/-- Variance of the mini-batch gradient: for a mini-batch `I` of `b ≥ 1`
independent uniform row indices,

  `E_I ‖∇F_I(x) - ∇F(x)‖₂² = b⁻¹ · m⁻¹ ∑_i ‖∇ℓ_i(x) - ∇F(x)‖₂²`.

The cross terms of two different positions of the mini-batch vanish by
independence. -/
theorem glmBatchGradient_variance {m n : ℕ} [NeZero m] (δ : ℝ → ℝ → ℝ)
    (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ) {b : ℕ} (hb : 0 < b) (x : Fin n → ℝ) :
    finiteUniformExpectation (Fin b → Fin m)
        (fun I => vecNorm2
          (fun k => glmBatchGradient δ A yv b x I k - glmGradient δ A yv x k) ^ 2) =
      (b : ℝ)⁻¹ * glmSampleVariance δ A yv x := by
  have hb' : (b : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hb.ne'
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne m)
  have hmean : ∀ k,
      finiteUniformExpectation (Fin m)
        (fun i => glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) = 0 := by
    intro k
    simp only [finiteUniformExpectation, glmGradient, Fintype.card_fin,
      Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp
    ring
  have hpt : ∀ I : Fin b → Fin m,
      vecNorm2 (fun k => glmBatchGradient δ A yv b x I k - glmGradient δ A yv x k) ^ 2 =
        ∑ k : Fin n, ((b : ℝ)⁻¹) ^ 2 *
          (∑ t : Fin b,
            (glmSampleGradient δ A yv (I t) x k - glmGradient δ A yv x k)) ^ 2 := by
    intro I
    rw [vecNorm2_sq]
    unfold vecNorm2Sq
    refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [glmBatchGradient, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hk : ∀ k : Fin n,
      finiteUniformExpectation (Fin b → Fin m)
          (fun I => ((b : ℝ)⁻¹) ^ 2 *
            (∑ t : Fin b,
              (glmSampleGradient δ A yv (I t) x k - glmGradient δ A yv x k)) ^ 2) =
        (b : ℝ)⁻¹ * ((m : ℝ)⁻¹ * ∑ i : Fin m,
          (glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) ^ 2) := by
    intro k
    rw [finiteUniformExpectation_const_mul,
      finiteUniformExpectation_pi_sum_sq (Fin b) (Fin m)
        (fun i => glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) (hmean k)]
    simp only [finiteUniformExpectation, Fintype.card_fin]
    field_simp
  simp only [hpt]
  rw [finiteUniformExpectation_sum, Finset.sum_congr rfl (fun k _ => hk k)]
  simp only [glmSampleVariance, vecNorm2_sq, vecNorm2Sq]
  rw [← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_comm]

/-- The variance bound of Assumption 5.5 for the GLM, in the form of the
hypothesis `hdrawVar` of `casgd_paper_global_finite_horizon_uniform_sampling`
with `batch = b`: if the per-sample variance at `x` is at most `σ2`, then
`E_I ‖∇F_I(x) - ∇F(x)‖₂² ≤ σ2 / b`. The bound on the per-sample variance is a
hypothesis. -/
theorem glmBatchGradient_variance_le {m n : ℕ} [NeZero m] (δ : ℝ → ℝ → ℝ)
    (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ) {b : ℕ} (hb : 0 < b) (x : Fin n → ℝ)
    {σ2 : ℝ} (hσ : glmSampleVariance δ A yv x ≤ σ2) :
    finiteUniformExpectation (Fin b → Fin m)
        (fun I => vecNorm2
          (fun k => glmBatchGradient δ A yv b x I k - glmGradient δ A yv x k) ^ 2) ≤
      σ2 / b := by
  rw [glmBatchGradient_variance δ A yv hb x, div_eq_inv_mul]
  exact mul_le_mul_of_nonneg_left hσ (inv_nonneg.mpr (Nat.cast_nonneg b))

/-- An admissible `σ_F²` from Assumptions 5.1 and 5.2: if `‖a_i‖₂ ≤ 1` for every
row and `|δ(a_i x, y_i)| ≤ D_δ` for every row, then the per-sample variance at
`x` is at most `D_δ²`. The variance is at most the second moment
`m⁻¹ ∑_i ‖∇ℓ_i(x)‖₂²`, and `‖∇ℓ_i(x)‖₂ = |δ(a_i x, y_i)| ‖a_i‖₂ ≤ D_δ`. Both
bounds are hypotheses. -/
theorem glmSampleVariance_le_sq_of_bounded_residual {m n : ℕ} [NeZero m]
    (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ) (x : Fin n → ℝ)
    {Dδ : ℝ} (hδ : ∀ i, |δ (∑ k : Fin n, A i k * x k) (yv i)| ≤ Dδ)
    (hA : ∀ i, vecNorm2 (A i) ≤ 1) :
    glmSampleVariance δ A yv x ≤ Dδ ^ 2 := by
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne m)
  have hm0 : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  -- Variance is at most the second moment, coordinate by coordinate.
  have hcoord : ∀ k : Fin n,
      ∑ i : Fin m, (glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) ^ 2 ≤
        ∑ i : Fin m, glmSampleGradient δ A yv i x k ^ 2 := by
    intro k
    have hsum : ∑ i : Fin m, glmSampleGradient δ A yv i x k =
        (m : ℝ) * glmGradient δ A yv x k := by
      simp only [glmGradient]
      field_simp
    have hdiff : ∑ i : Fin m, glmSampleGradient δ A yv i x k ^ 2
        - ∑ i : Fin m, (glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) ^ 2 =
          (m : ℝ) * glmGradient δ A yv x k ^ 2 := by
      rw [← Finset.sum_sub_distrib,
        Finset.sum_congr rfl (fun i _ => show
          glmSampleGradient δ A yv i x k ^ 2
              - (glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) ^ 2 =
            2 * glmGradient δ A yv x k * glmSampleGradient δ A yv i x k
              - glmGradient δ A yv x k ^ 2 by ring),
        Finset.sum_sub_distrib, ← Finset.mul_sum, hsum, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    nlinarith [mul_nonneg hm0 (sq_nonneg (glmGradient δ A yv x k))]
  -- Each per-sample gradient has norm at most `Dδ`.
  have hnorm : ∀ i : Fin m, vecNorm2 (glmSampleGradient δ A yv i x) ^ 2 ≤ Dδ ^ 2 := by
    intro i
    have hD0 : 0 ≤ Dδ := (abs_nonneg _).trans (hδ i)
    have h1 : vecNorm2 (glmSampleGradient δ A yv i x) ≤ Dδ := by
      unfold glmSampleGradient
      rw [vecNorm2_smul, abs_neg]
      calc |δ (∑ k' : Fin n, A i k' * x k') (yv i)| * vecNorm2 (fun k => A i k)
          ≤ Dδ * 1 := mul_le_mul (hδ i) (hA i) (vecNorm2_nonneg _) hD0
        _ = Dδ := mul_one Dδ
    exact pow_le_pow_left₀ (vecNorm2_nonneg _) h1 2
  have hle : ∑ i : Fin m,
      vecNorm2 (fun k => glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) ^ 2 ≤
        (m : ℝ) * Dδ ^ 2 := by
    calc ∑ i : Fin m,
          vecNorm2 (fun k => glmSampleGradient δ A yv i x k - glmGradient δ A yv x k) ^ 2
        ≤ ∑ i : Fin m, vecNorm2 (glmSampleGradient δ A yv i x) ^ 2 := by
          simp only [vecNorm2_sq, vecNorm2Sq]
          rw [Finset.sum_comm, Finset.sum_comm (γ := Fin m)]
          exact Finset.sum_le_sum (fun k _ => hcoord k)
      _ ≤ ∑ _i : Fin m, Dδ ^ 2 := Finset.sum_le_sum (fun i _ => hnorm i)
      _ = (m : ℝ) * Dδ ^ 2 := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  calc glmSampleVariance δ A yv x
      ≤ (m : ℝ)⁻¹ * ((m : ℝ) * Dδ ^ 2) :=
        mul_le_mul_of_nonneg_left hle (inv_nonneg.mpr hm0)
    _ = Dδ ^ 2 := by rw [← mul_assoc, inv_mul_cancel₀ hm', one_mul]

/-! ## Existence of the exact outer iteration -/

namespace OuterIteration

variable {s b n P : ℕ}

/-- Mini-batch SGD recursion on the blocks of `D`, from the starting iterate. -/
private noncomputable def sgdInner (D : OuterIteration s b n P) : ℕ → Fin n → ℝ
  | 0 => D.x
  | j + 1 => fun k =>
      sgdInner D j k + D.α * ∑ i : Fin (s * b),
        if (i : ℕ) / b = j then
          D.Y i k * D.δ (∑ k' : Fin n, D.Y i k' * sgdInner D j k') (D.y i)
        else 0

/-- Existence of the exact inner loop and iterate: for every block `Y`, labels,
starting iterate, step size, and residual function (the fields of `D₀` other
than `d`, `z`, `xs`), there are `d`, `z`, and `x⁽ˢ⁾` that satisfy `IsExact`.
They are the residuals, margins, and final iterate of the mini-batch SGD
recursion `x_{j+1} = x_j + α ∑_{i : i / b = j} δ(Y_i x_j, y_i) Y_iᵀ`. -/
theorem exists_isExact (D₀ : OuterIteration s b n P) :
    ∃ (d z : Fin (s * b) → ℝ) (xs : Fin n → ℝ),
      ({ D₀ with d := d, z := z, xs := xs } : OuterIteration s b n P).IsExact := by
  refine ⟨fun i => D₀.δ (∑ k : Fin n, D₀.Y i k * sgdInner D₀ ((i : ℕ) / b) k) (D₀.y i),
    fun i => ∑ k : Fin n, D₀.Y i k * sgdInner D₀ ((i : ℕ) / b) k, sgdInner D₀ s, ?_⟩
  set D : OuterIteration s b n P :=
    { D₀ with
      d := fun i => D₀.δ (∑ k : Fin n, D₀.Y i k * sgdInner D₀ ((i : ℕ) / b) k) (D₀.y i)
      z := fun i => ∑ k : Fin n, D₀.Y i k * sgdInner D₀ ((i : ℕ) / b) k
      xs := sgdInner D₀ s }
  have hw : ∀ j, D.xin j = sgdInner D₀ j := by
    intro j
    induction j with
    | zero => exact D.xin_zero
    | succ j ih =>
        funext k
        rw [D.xin_succ_aux j k, ih]
        show _ = sgdInner D₀ j k + D₀.α * ∑ i : Fin (s * b),
          if (i : ℕ) / b = j then
            D₀.Y i k * D₀.δ (∑ k' : Fin n, D₀.Y i k' * sgdInner D₀ j k') (D₀.y i)
          else 0
        congr 2
        refine Finset.sum_congr rfl (fun i _ => ?_)
        split_ifs with hi
        · show D₀.Y i k
              * D₀.δ (∑ k' : Fin n, D₀.Y i k' * sgdInner D₀ ((i : ℕ) / b) k') (D₀.y i) = _
          rw [hi]
        · rfl
  refine ⟨fun i => ?_, fun _ => rfl, fun k => ?_⟩
  · show ∑ k : Fin n, D.Y i k * sgdInner D₀ ((i : ℕ) / b) k = _
    rw [← hw]
    exact D.margin_xin_aux i
  · show sgdInner D₀ s k = _
    rw [← hw]
    exact D.xin_last_aux k

end OuterIteration

end SStep.CASGD
