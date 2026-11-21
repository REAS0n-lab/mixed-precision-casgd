-- SStep/CASGD/GLMConvergence.lean

import SStep.CASGD.GLMSmoothness
import SStep.CASGD.MiniBatch
import SStep.CASGD.MixedPrecisionTheorem

/-!
# Theorem 5.8 for the GLM objective

`casgd_glm_finite_horizon_of_block_error` is Theorem 5.8 for
`F(x) = m⁻¹ ∑_i ℓ(a_i x, y_i)` with mini-batches of `b` independent uniform row
indices. Compared with `casgd_paper_global_finite_horizon_uniform_sampling`,
the following hypotheses are derived instead of assumed:

* first-order smoothness with `L_F = L_σ`, from Assumptions 5.1 and 5.2
  (`glm_firstOrderSmooth_of_row_norm_le`);
* the first-order form of strong convexity, from its standard definition on
  `X_R` (`firstOrderStronglyConvexOn_of_strongly_convex`);
* unbiasedness and the variance bound `σ_F² / b` of the mini-batch gradient,
  from a bound `σ_F²` on the per-sample gradient variance
  (`glmBatchGradient_unbiased`, `glmBatchGradient_variance_le`);
* the identification of the exact CA-SGD block with `s` mini-batch SGD steps
  (`stochasticBlockState_glmBatchGradient_eq_xs`).

The per-block perturbation is the difference between the computed iterate
`x̂⁽ˢ⁾` and the exact iterate `x⁽ˢ⁾` of an `OuterIteration` on the sampled
rows. In `casgd_glm_finite_horizon_of_block_error` its bound by `ρ` is a
hypothesis. `casgd_glm_finite_horizon_mixed_precision` obtains it from
Theorem 5.6 (`OuterIteration.mixed_precision_local_error_paper`): the
hypothesis becomes that every block satisfies the requirements of
`OuterIteration.IsComputed` with `τ < 1` and `ρ_block ≤ ρ`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-- The outer iteration `D` is block `h` of the sample path `ω`: its step size
is `α = η / b`, its residual is `δ`, and row `i` of its block is the row of `A`
(with its label) selected by entry `i % b` of the mini-batch drawn for inner
step `i / b` of block `h`, i.e. draw number `h s + i / b` of `ω`. -/
structure OuterIteration.IsSampledBlock {m n s b P T : ℕ} [NeZero m]
    (D : OuterIteration s b n P) (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ)
    (yv : Fin m → ℝ) (η : ℝ) (hb : 0 < b)
    (ω : SamplePath T (Fin b → Fin m)) (h : ℕ) : Prop where
  step : D.α = η / b
  residual : D.δ = δ
  rows : ∀ i : Fin (s * b),
    D.Y i = A (samplePathDraw ω (h * s + (i : ℕ) / b) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩)
  labels : ∀ i : Fin (s * b),
    D.y i = yv (samplePathDraw ω (h * s + (i : ℕ) / b) ⟨(i : ℕ) % b, Nat.mod_lt _ hb⟩)

/-- **SGD convergence for the GLM objective** (Theorem 5.8, Eq. (15)), with
the per-block error of the computed iteration bounded by `ρ`.

Setting: `A` has `m` rows and `n` features, `F = glmObjective ℓ A yv`, each
draw of the sample path is a mini-batch of `b` independent uniform row indices,
and `X_R = {x | ‖x‖₂ ≤ Rad}`.

Hypotheses.

* Assumption 5.1: `hrow`.
* Assumption 5.2: `hℓ` (`δ = -∂ℓ/∂r`) and `hδ` (`δ` is `L_σ`-Lipschitz in the
  margin).
* Assumption 5.5: `hsc` (`F` is `μ_F`-strongly convex on `X_R`), `hmin` and
  `hxstar` (`x⋆` minimizes `F` over `ℝⁿ` and lies in the interior of `X_R`),
  `hvar` (the per-sample gradient variance is at most `σ_F²` on `X_R`), and
  `η ≤ 1/L_σ`. The paper requires `η ≤ 1/L_F`; Appendix A.4 shows
  `L_F ≤ L_σ`, and the theorem is stated with the smoothness constant `L_σ`.
* Assumption 5.4 for the exact inner iterates: `hXR`.
* `hadapt`: for `h < M`, the iterate `x̂_h` depends only on the draws of
  blocks `0` to `h - 1`.
* `hblock`: for every block there is an outer iteration on the sampled rows
  that starts at `x̂_h`, whose exact quantities satisfy `IsExact`, whose
  computed iterate is `x̂_{h+1}`, and whose error satisfies
  `‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ ρ`.

Conclusion: the expected-distance bound Eq. (15) and the final-loss bounds of
Theorem 5.8, with `L_σ` in place of `L_F`. The expectation is the uniform
average over sample paths; bounds assumed almost surely in the paper are
required for every sample path. -/
theorem casgd_glm_finite_horizon_of_block_error
    {m n s b P T : ℕ} [NeZero m] (M : ℕ) (hb : 0 < b) (hn : 0 < n)
    (ℓ δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ)
    (η μ σ2 χ ρ Lσ Rad : ℝ)
    (hT : M * s ≤ T) (hη : 0 < η) (hμ : 0 < μ) (hLσ : 0 < Lσ) (hηL : η ≤ 1 / Lσ)
    (hχ : 0 < χ) (hρ0 : 0 ≤ ρ) (hq1 : (1 + χ) * (1 - μ * η) ^ s < 1)
    (hrow : ∀ i, vecNorm2 (A i) ≤ 1)
    (hℓ : ∀ i r, HasDerivAt (fun r => ℓ r (yv i)) (-(δ r (yv i))) r)
    (hδ : ∀ i r r', |δ r (yv i) - δ r' (yv i)| ≤ Lσ * |r - r'|)
    (hsc : ∀ x ∈ {x : Fin n → ℝ | vecNorm2 x ≤ Rad},
      ∀ y ∈ {x : Fin n → ℝ | vecNorm2 x ≤ Rad}, ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
        glmObjective ℓ A yv (fun k => x k + t * (y k - x k)) ≤
          (1 - t) * glmObjective ℓ A yv x + t * glmObjective ℓ A yv y
            - (μ / 2) * t * (1 - t) * vecNorm2 (fun k => y k - x k) ^ 2)
    (xstar : Fin n → ℝ)
    (hmin : ∀ y, glmObjective ℓ A yv xstar ≤ glmObjective ℓ A yv y)
    (hxstar : vecNorm2 xstar < Rad)
    (hvar : ∀ x : Fin n → ℝ, vecNorm2 x ≤ Rad → glmSampleVariance δ A yv x ≤ σ2)
    (xhat : ℕ → SamplePath T (Fin b → Fin m) → Fin n → ℝ) (x0 : Fin n → ℝ)
    (hinit : ∀ ω, xhat 0 ω = x0)
    (hadapt : ∀ h, h < M → DependsOnPrefix (h * s) (xhat h))
    (hXR : ∀ h, h < M → ∀ t, t < s → ∀ ω,
      vecNorm2 (stochasticBlockState
        (fun t => sgdSampleStep η (glmBatchGradient δ A yv b) (h * s + t)) t (xhat h) ω) ≤ Rad)
    (hblock : ∀ h, h < M → ∀ ω, ∃ D : OuterIteration s b n P,
      D.IsSampledBlock δ A yv η hb ω h ∧ D.IsExact ∧ D.x = xhat h ω ∧
        D.xhat = xhat (h + 1) ω ∧ vecNorm2 (fun k => D.xhat k - D.xs k) ≤ ρ) :
    expectedSqDist (samplePathExpectation T (Fin b → Fin m)) xhat xstar M ≤
        paperGlobalDistanceBound x0 xstar μ η σ2 χ ρ b s M
      ∧
    (expectedLossGap (samplePathExpectation T (Fin b → Fin m)) (glmObjective ℓ A yv)
          xhat xstar M ≤
        (Lσ / 2) * expectedSqDist (samplePathExpectation T (Fin b → Fin m)) xhat xstar M
      ∧
    expectedLossGap (samplePathExpectation T (Fin b → Fin m)) (glmObjective ℓ A yv)
          xhat xstar M ≤
        (Lσ / 2) * paperGlobalDistanceBound x0 xstar μ η σ2 χ ρ b s M) := by
  -- The exact block map applied to `x̂_h`, and the perturbation `e_h`.
  let Φ : ℕ → SamplePath T (Fin b → Fin m) → Fin n → ℝ := fun h =>
    stochasticBlockState
      (fun t => sgdSampleStep η (glmBatchGradient δ A yv b) (h * s + t)) s (xhat h)
  let e : ℕ → SamplePath T (Fin b → Fin m) → Fin n → ℝ :=
    fun h ω i => xhat (h + 1) ω i - Φ h ω i
  have hΦ : ∀ h, h < M → ∀ ω, ∃ D : OuterIteration s b n P,
      Φ h ω = D.xs ∧ D.xhat = xhat (h + 1) ω ∧
        vecNorm2 (fun k => D.xhat k - D.xs k) ≤ ρ := by
    intro h hh ω
    obtain ⟨D, hS, hE, hx, hxh, hρ⟩ := hblock h hh ω
    exact ⟨D, stochasticBlockState_glmBatchGradient_eq_xs δ A yv η hb ω h D hE
      hS.step hS.residual hS.rows hS.labels (xhat h) hx.symm, hxh, hρ⟩
  refine casgd_paper_global_finite_horizon_uniform_sampling (Row := Fin b → Fin m)
    T s M b η μ σ2 χ ρ Lσ hT hη hμ hb hLσ hηL hχ hρ0 hq1
    (glmObjective ℓ A yv) (glmGradient δ A yv) {x : Fin n → ℝ | vecNorm2 x ≤ Rad}
    xhat x0 xstar
    (firstOrderStronglyConvexOn_of_strongly_convex _ _ _ μ hsc
      (fun x _ h => glmObjective_hasDerivAt_line ℓ δ A yv hℓ x h))
    (glm_firstOrderSmooth_of_row_norm_le (Nat.pos_of_ne_zero (NeZero.ne m)) ℓ δ Lσ hLσ.le
      A hrow yv hℓ hδ)
    hmin hxstar.le (exists_mem_ball_ne_of_norm_lt hn Rad xstar hxstar)
    (glmBatchGradient δ A yv b)
    (fun x _ i => glmBatchGradient_unbiased δ A yv hb x i)
    (fun x hx => glmBatchGradient_variance_le δ A yv hb x (hvar x hx))
    e hinit ?_ hXR ?_ ?_
  · intro h _ ω
    funext i
    simp only [e, Φ]
    ring
  · intro h hh ω
    obtain ⟨D, hxs, hxh, hρ⟩ := hΦ h hh ω
    have he : e h ω = fun k => D.xhat k - D.xs k := by
      funext k
      simp only [e, hxs, hxh]
    rw [he]
    exact hρ
  · intro h hh ω ω' hag
    have h1 : xhat (h + 1) ω = xhat (h + 1) ω' := hadapt (h + 1) hh ω ω' hag
    have hbase : DependsOnPrefix (h * s + s) (Φ h) :=
      stochasticBlockState_sgdSampleStep_dependsOnPrefix η (glmBatchGradient δ A yv b)
        (h * s) (xhat h) (hadapt h (by omega)) s
    have h2 : Φ h ω = Φ h ω' :=
      hbase ω ω' (fun t ht => hag t (by rw [Nat.add_mul, Nat.one_mul]; exact ht))
    funext i
    simp only [e, h1, h2]

/-- **SGD convergence of mixed-precision CA-SGD for the GLM objective**
(Theorem 5.8 with `ρ` supplied by Theorem 5.6).

The hypotheses on the objective, the sampling, and the exact iterates are those
of `casgd_glm_finite_horizon_of_block_error`, with `L_σ = R.Lσ`. The hypothesis
on the computed iteration is `hblock`: for every block `h < M` and every sample
path there is an outer iteration `D` on the sampled rows that starts at `x̂_h`
and ends at `x̂_{h+1}`, such that

* the exact quantities of `D` satisfy `IsExact`;
* the computed quantities satisfy the requirements `IsComputed R zmax` of
  Theorem 5.6, and every computed corrected margin satisfies `|ẑ_i| ≤ z_max`;
* `τ < 1` and `ρ_block ≤ ρ` for the budget of Theorem 5.6 with the constants
  of the paper (`D.paperBudget R`).

This is the statement of the paragraph "Scope" after Theorem 5.8: `ρ` is a
uniform bound on the local radius `ρ_block` of every block, which requires
`τ < 1` and `|ẑ_j| ≤ z_max` on every block. These conditions, Assumption 5.4,
and `hadapt` are hypotheses; the theorem does not establish them for a given
data set or recipe. -/
theorem casgd_glm_finite_horizon_mixed_precision
    {m n s b P T : ℕ} [NeZero m] (M : ℕ) (hb : 0 < b) (hn : 0 < n) (hs : 0 < s)
    (ℓ δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ)
    (R : KernelParams) (zmax η μ σ2 χ ρ Rad : ℝ) (hR : R.Nonneg)
    (hT : M * s ≤ T) (hη : 0 < η) (hμ : 0 < μ) (hLσ : 0 < R.Lσ) (hηL : η ≤ 1 / R.Lσ)
    (hχ : 0 < χ) (hρ0 : 0 ≤ ρ) (hq1 : (1 + χ) * (1 - μ * η) ^ s < 1)
    (hrow : ∀ i, vecNorm2 (A i) ≤ 1)
    (hℓ : ∀ i r, HasDerivAt (fun r => ℓ r (yv i)) (-(δ r (yv i))) r)
    (hδ : ∀ i r r', |δ r (yv i) - δ r' (yv i)| ≤ R.Lσ * |r - r'|)
    (hsc : ∀ x ∈ {x : Fin n → ℝ | vecNorm2 x ≤ Rad},
      ∀ y ∈ {x : Fin n → ℝ | vecNorm2 x ≤ Rad}, ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
        glmObjective ℓ A yv (fun k => x k + t * (y k - x k)) ≤
          (1 - t) * glmObjective ℓ A yv x + t * glmObjective ℓ A yv y
            - (μ / 2) * t * (1 - t) * vecNorm2 (fun k => y k - x k) ^ 2)
    (xstar : Fin n → ℝ)
    (hmin : ∀ y, glmObjective ℓ A yv xstar ≤ glmObjective ℓ A yv y)
    (hxstar : vecNorm2 xstar < Rad)
    (hvar : ∀ x : Fin n → ℝ, vecNorm2 x ≤ Rad → glmSampleVariance δ A yv x ≤ σ2)
    (xhat : ℕ → SamplePath T (Fin b → Fin m) → Fin n → ℝ) (x0 : Fin n → ℝ)
    (hinit : ∀ ω, xhat 0 ω = x0)
    (hadapt : ∀ h, h < M → DependsOnPrefix (h * s) (xhat h))
    (hXR : ∀ h, h < M → ∀ t, t < s → ∀ ω,
      vecNorm2 (stochasticBlockState
        (fun t => sgdSampleStep η (glmBatchGradient δ A yv b) (h * s + t)) t (xhat h) ω) ≤ Rad)
    (hblock : ∀ h, h < M → ∀ ω, ∃ D : OuterIteration s b n P,
      D.IsSampledBlock δ A yv η hb ω h ∧ D.IsExact ∧ D.x = xhat h ω ∧
        D.xhat = xhat (h + 1) ω ∧ D.IsComputed R zmax ∧ (∀ i, |D.zhat i| ≤ zmax) ∧
        (D.paperBudget R).τ < 1 ∧ (D.paperBudget R).ρblock ≤ ρ) :
    expectedSqDist (samplePathExpectation T (Fin b → Fin m)) xhat xstar M ≤
        paperGlobalDistanceBound x0 xstar μ η σ2 χ ρ b s M
      ∧
    (expectedLossGap (samplePathExpectation T (Fin b → Fin m)) (glmObjective ℓ A yv)
          xhat xstar M ≤
        (R.Lσ / 2) * expectedSqDist (samplePathExpectation T (Fin b → Fin m)) xhat xstar M
      ∧
    expectedLossGap (samplePathExpectation T (Fin b → Fin m)) (glmObjective ℓ A yv)
          xhat xstar M ≤
        (R.Lσ / 2) * paperGlobalDistanceBound x0 xstar μ η σ2 χ ρ b s M) := by
  refine casgd_glm_finite_horizon_of_block_error (P := P) M hb hn ℓ δ A yv η μ σ2 χ ρ R.Lσ Rad
    hT hη hμ hLσ hηL hχ hρ0 hq1 hrow hℓ hδ hsc xstar hmin hxstar hvar xhat x0 hinit
    hadapt hXR ?_
  intro h hh ω
  obtain ⟨D, hS, hE, hx, hxh, hC, hz, hτ, hρ⟩ := hblock h hh ω
  have hα : 0 ≤ D.α := by
    rw [hS.step]
    exact div_nonneg hη.le (Nat.cast_nonneg b)
  have hLip : ∀ (i : Fin (s * b)) (r r' : ℝ),
      |D.δ r (D.y i) - D.δ r' (D.y i)| ≤ R.Lσ * |r - r'| := by
    intro i r r'
    rw [hS.residual, hS.labels i]
    exact hδ _ r r'
  exact ⟨D, hS, hE, hx, hxh,
    le_trans (D.mixed_precision_local_error_paper R zmax hs hR hα hLip hE hC hz hτ).2 hρ⟩

end SStep.CASGD
