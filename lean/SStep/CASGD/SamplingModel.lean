-- SStep/CASGD/SamplingModel.lean

import SStep.CASGD.FiniteProbability
import SStep.CASGD.OptimizationModel

/-!
# Mini-batch SGD on uniform draws with replacement

`casgd_paper_global_finite_horizon_of_optimization_model` (module
`OptimizationModel`) assumes three conditions on conditional expectations:
`hsgdLaw`, `hunbiased`, and `hvar`. This module derives them on the finite
sample-path model of `FiniteProbability` (Algorithm 1, line 1: independent
uniform draws with replacement), from two conditions on a single draw.

One draw `r : Row` is one mini-batch, and `gstoch x r` is the mini-batch
gradient at `x`. Inner step `t` of outer iteration `h` uses draw number
`h * s + t` of the sample path: `x ↦ x - η gstoch x (ω (h * s + t))`
(`sgdSampleStep`).

## Main results

* `finiteUniformExpectation_pi_coordinate`: the uniform average over a finite
  product of a function of one coordinate is the uniform average over that
  coordinate.
* `samplePathConditionalExpectation_congr_prefix`: the conditional expectation
  at level `k`, evaluated at `ω0`, depends only on the values of the integrand
  at the sample paths that share the first `k` draws of `ω0`.
* `samplePathConditionalExpectation_adapted_draw`: for a random variable `Y`
  that depends only on the first `k` draws, the conditional expectation at
  level `k` of `G (Y ω) (ω k)` equals, at `ω0`, the uniform average of
  `G (Y ω0) r` over `r : Row`.
* `stochasticBlockState_sgdSampleStep_dependsOnPrefix`: the exact inner iterate
  before inner step `t` of a block that starts at level `base` depends only on
  the first `base + t` draws.
* `casgd_paper_global_finite_horizon_uniform_sampling`: the conclusions of
  Theorem 5.8 for mini-batch SGD on this model, from the optimization model of
  Assumption 5.5, the two conditions on a single draw, `η ≤ 1/L_F`, and
  Assumption 5.4 for the exact inner iterates.

All sums are finite, so the measure-theoretic conditional expectation of
Mathlib is not used.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## One coordinate of a uniform product -/

/-- The uniform average over `ι → Row` of a function of the coordinate `j` is
the uniform average over `Row`: the coordinates of a uniform sample path are
uniform. -/
theorem finiteUniformExpectation_pi_coordinate (ι : Type) [Fintype ι]
    [DecidableEq ι] (Row : Type) [Fintype Row] [Nonempty Row]
    (j : ι) (f : Row → ℝ) :
    finiteUniformExpectation (ι → Row) (fun w => f (w j)) =
      finiteUniformExpectation Row f := by
  calc
    finiteUniformExpectation (ι → Row) (fun w => f (w j))
        = finiteUniformExpectation (Row × ({i : ι // i ≠ j} → Row))
            (fun p => f p.1) :=
          finiteUniformExpectation_equiv (ι → Row)
            (Row × ({i : ι // i ≠ j} → Row)) (Equiv.funSplitAt j Row)
            (fun p => f p.1)
    _ = finiteUniformExpectation Row
          (fun r => finiteUniformExpectation ({i : ι // i ≠ j} → Row)
            (fun _ => f r)) :=
          finiteUniformExpectation_product Row ({i : ι // i ≠ j} → Row)
            (fun p => f p.1)
    _ = finiteUniformExpectation Row f := by
          congr 1
          funext r
          exact finiteUniformExpectation_const _ (f r)

/-! ## Draws and dependence on a prefix -/

/-- Draw number `k` of a sample path. For `k ≥ T` the path has no such draw
and the value is an arbitrary element of `Row`; the convergence theorem uses
only `k < T`. -/
noncomputable def samplePathDraw {T : ℕ} {Row : Type} [Nonempty Row]
    (ω : SamplePath T Row) (k : ℕ) : Row :=
  if hk : k < T then ω ⟨k, hk⟩ else Classical.arbitrary Row

/-- `Y` depends only on the first `k` draws of the sample path: sample paths
that agree on all draws with index less than `k` give the same value. This is
measurability with respect to level `k` of the filtration by prefixes. -/
def DependsOnPrefix {T : ℕ} {Row : Type} {α : Type} (k : ℕ)
    (Y : SamplePath T Row → α) : Prop :=
  ∀ ω ω' : SamplePath T Row,
    (∀ t : Fin T, (t : ℕ) < k → ω t = ω' t) → Y ω = Y ω'

/-- Draw number `k` depends only on the first `k + 1` draws. -/
theorem samplePathDraw_dependsOnPrefix {T : ℕ} {Row : Type} [Nonempty Row]
    (k : ℕ) :
    DependsOnPrefix (k + 1) (fun ω : SamplePath T Row => samplePathDraw ω k) := by
  intro ω ω' h
  by_cases hk : k < T
  · simpa [samplePathDraw, hk] using h ⟨k, hk⟩ (Nat.lt_succ_self k)
  · simp [samplePathDraw, hk]

/-! ## Conditional expectation given a prefix -/

/-- The conditional expectation at level `k`, evaluated at `ω0`: the uniform
average over the draws with index at least `k`, with the first `k` draws taken
from `ω0`. -/
theorem samplePathConditionalExpectation_apply (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] (k : ℕ) (Y : SamplePath T Row → ℝ)
    (ω0 : SamplePath T Row) :
    samplePathConditionalExpectation T Row k Y ω0 =
      finiteUniformExpectation (SampleSuffix T Row k)
        (fun sfx =>
          Y ((samplePathSplit T Row k).symm
            ((samplePathSplit T Row k ω0).1, sfx))) :=
  rfl

/-- The conditional expectation at level `k`, evaluated at `ω0`, depends only
on the values of the integrand at the sample paths that share the first `k`
draws of `ω0`. -/
theorem samplePathConditionalExpectation_congr_prefix (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] (k : ℕ) (Y Z : SamplePath T Row → ℝ)
    (ω0 : SamplePath T Row)
    (h : ∀ ω : SamplePath T Row,
      (∀ t : Fin T, (t : ℕ) < k → ω t = ω0 t) → Y ω = Z ω) :
    samplePathConditionalExpectation T Row k Y ω0 =
      samplePathConditionalExpectation T Row k Z ω0 := by
  rw [samplePathConditionalExpectation_apply,
    samplePathConditionalExpectation_apply]
  congr 1
  funext sfx
  apply h
  intro t ht
  simp [samplePathSplit, ht]

/-- For `k < T`, the conditional expectation at level `k` of a function of
draw number `k` is its uniform average over `Row`: draw `k` is uniform and
independent of the first `k` draws. -/
theorem samplePathConditionalExpectation_draw (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] (k : ℕ) (hk : k < T) (f : Row → ℝ)
    (ω0 : SamplePath T Row) :
    samplePathConditionalExpectation T Row k
        (fun ω => f (samplePathDraw ω k)) ω0 =
      finiteUniformExpectation Row f := by
  rw [samplePathConditionalExpectation_apply]
  have hpt : ∀ sfx : SampleSuffix T Row k,
      samplePathDraw
          ((samplePathSplit T Row k).symm
            ((samplePathSplit T Row k ω0).1, sfx)) k =
        sfx ⟨⟨k, hk⟩, lt_irrefl k⟩ := by
    intro sfx
    simp [samplePathDraw, samplePathSplit, hk]
  simp only [hpt]
  exact finiteUniformExpectation_pi_coordinate {t : Fin T // ¬ (t : ℕ) < k} Row
    ⟨⟨k, hk⟩, lt_irrefl k⟩ f

/-- Conditional expectation of a function of the past and of the current draw.
Let `k < T` and let `Y` depend only on the first `k` draws. Then, at `ω0`, the
conditional expectation at level `k` of `G (Y ω) (ω k)` is the uniform average
over `r : Row` of `G (Y ω0) r`. -/
theorem samplePathConditionalExpectation_adapted_draw (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] {α : Type} (k : ℕ) (hk : k < T)
    (Y : SamplePath T Row → α) (hY : DependsOnPrefix k Y)
    (G : α → Row → ℝ) (ω0 : SamplePath T Row) :
    samplePathConditionalExpectation T Row k
        (fun ω => G (Y ω) (samplePathDraw ω k)) ω0 =
      finiteUniformExpectation Row (fun r => G (Y ω0) r) := by
  rw [← samplePathConditionalExpectation_draw T Row k hk
    (fun r => G (Y ω0) r) ω0]
  apply samplePathConditionalExpectation_congr_prefix
  intro ω hω
  rw [hY ω ω0 hω]

/-! ## Mini-batch SGD steps on a sample path -/

/-- The mini-batch SGD step that uses draw number `k`:
`x ↦ x - η gstoch x (ω k)`, applied to a random iterate. -/
noncomputable def sgdSampleStep {T : ℕ} {Row : Type} [Nonempty Row] {n : ℕ}
    (η : ℝ) (gstoch : (Fin n → ℝ) → Row → Fin n → ℝ) (k : ℕ)
    (Y : SamplePath T Row → Fin n → ℝ) : SamplePath T Row → Fin n → ℝ :=
  fun ω i => Y ω i - η * gstoch (Y ω) (samplePathDraw ω k) i

/-- If the iterate depends only on the first `k` draws, the iterate after the
step with draw number `k` depends only on the first `k + 1` draws. -/
theorem sgdSampleStep_dependsOnPrefix {T : ℕ} {Row : Type} [Nonempty Row]
    {n : ℕ} (η : ℝ) (gstoch : (Fin n → ℝ) → Row → Fin n → ℝ) (k : ℕ)
    (Y : SamplePath T Row → Fin n → ℝ) (hY : DependsOnPrefix k Y) :
    DependsOnPrefix (k + 1) (sgdSampleStep η gstoch k Y) := by
  intro ω ω' h
  have hy : Y ω = Y ω' := hY ω ω' (fun t ht => h t (Nat.lt_succ_of_lt ht))
  have hd : samplePathDraw ω k = samplePathDraw ω' k :=
    samplePathDraw_dependsOnPrefix k ω ω' h
  unfold sgdSampleStep
  rw [hy, hd]

/-- Adaptedness of the exact inner iterates. In a block whose inner step `t`
uses draw number `base + t`, if the starting iterate depends only on the first
`base` draws, then the iterate after `t` inner steps depends only on the first
`base + t` draws. -/
theorem stochasticBlockState_sgdSampleStep_dependsOnPrefix {T : ℕ} {Row : Type}
    [Nonempty Row] {n : ℕ} (η : ℝ) (gstoch : (Fin n → ℝ) → Row → Fin n → ℝ)
    (base : ℕ) (Y0 : SamplePath T Row → Fin n → ℝ)
    (hY0 : DependsOnPrefix base Y0) :
    ∀ t, DependsOnPrefix (base + t)
      (stochasticBlockState (fun t => sgdSampleStep η gstoch (base + t)) t Y0)
  | 0 => hY0
  | t + 1 =>
      sgdSampleStep_dependsOnPrefix η gstoch (base + t) _
        (stochasticBlockState_sgdSampleStep_dependsOnPrefix η gstoch base Y0
          hY0 t)

/-! ## The convergence bound -/

/-- SGD convergence with a per-block perturbation (Theorem 5.8, Eq. (15)) for
mini-batch SGD on independent uniform draws with replacement (Algorithm 1,
line 1).

The sample space consists of the sample paths of `T ≥ M s` draws from the
finite type `Row`, with the uniform average as expectation. One draw is one
mini-batch, `gstoch x r` is the mini-batch gradient at `x` for the draw `r`,
and inner step `t` of outer iteration `h` is
`x ↦ x - η gstoch x (ω (h * s + t))`. Let `x̂_0 = x0` and
`x̂_{h+1} = Φ_h(x̂_h) + e_h` for `h < M`, where `Φ_h` is the composition of the
`s` inner steps of block `h`. Suppose:

* `hSC`, `hSM`, `hmin`, `hxstar`: `F` is `μ`-strongly convex on `X` and
  `LF`-smooth in first-order form with respect to `gradF`, and `xstar ∈ X`
  minimizes `F` over `ℝⁿ` (Assumption 5.5);
* `hX2`: `X` contains a point other than `xstar`, which holds when `xstar` is
  an interior point of `X_R` and `n ≥ 1`;
* `hηL`: `η ≤ 1/L_F`;
* `hdrawMean`: for `x ∈ X`, the uniform average of `gstoch x r` over
  `r : Row` is `gradF x` (unbiasedness, Assumption 5.5);
* `hdrawVar`: for `x ∈ X`, the uniform average of `‖gstoch x r - gradF x‖₂²`
  over `r : Row` is at most `σ_F² / b` (variance bound, Assumption 5.5);
* `hXR`: for `h < M` and `t < s`, the iterate before inner step `t` of block
  `h` lies in `X` for every sample path (Assumption 5.4 for the exact inner
  iterates);
* `herr`: `‖e_h‖₂ ≤ ρ` for every sample path and `h < M`;
* `headapted`: for `h + 1 < M`, the perturbation `e_h` depends only on the
  first `(h + 1) s` draws, the draws of blocks `0` to `h`. With the
  deterministic `x̂_0` this makes `x̂_h` a function of the first `h s` draws for
  every `h < M`, which is the measurability of `x̂_h` used in Appendix A.4. The
  perturbation of the last block is not restricted.

If `χ > 0` and `ω = (1 + χ) (1 - μ η)^s < 1`, then

  `E‖x̂_M - x⋆‖₂² ≤ ω^M ‖x0 - x⋆‖₂² + (1 - ω^M) R_χ²`

and `E[F(x̂_M) - F(x⋆)] ≤ (L_F/2) E‖x̂_M - x⋆‖₂²`. The third conjunct combines
the two bounds.

No hypothesis on conditional expectations remains: the conditions `hsgdLaw`,
`hunbiased`, and `hvar` of
`casgd_paper_global_finite_horizon_of_optimization_model` are derived from
`hdrawMean`, `hdrawVar`, and the adaptedness of the iterates. The conditions
on `F` and on a single draw, Assumption 5.4 (`hXR`), the perturbation bound
`herr`, and the deterministic initial iterate `hinit` remain hypotheses. -/
theorem casgd_paper_global_finite_horizon_uniform_sampling
    {Row : Type} [Fintype Row] [Nonempty Row] {nloc : ℕ} (T : ℕ)
    (s M batch : ℕ) (η μ σg2 χ ρ LF : ℝ)
    (hT : M * s ≤ T)
    (hη : 0 < η) (hμ : 0 < μ) (hbatch : 0 < batch)
    (hLF : 0 < LF) (hηL : η ≤ 1 / LF)
    (hχ : 0 < χ) (hρ0 : 0 ≤ ρ)
    (hq1 : (1 + χ) * (1 - μ * η) ^ s < 1)
    (F : (Fin nloc → ℝ) → ℝ) (gradF : (Fin nloc → ℝ) → Fin nloc → ℝ)
    (X : Set (Fin nloc → ℝ))
    (xhat : ℕ → SamplePath T Row → Fin nloc → ℝ)
    (x0 xstar : Fin nloc → ℝ)
    (hSC : FirstOrderStronglyConvexOn F gradF X μ)
    (hSM : FirstOrderSmooth F gradF LF)
    (hmin : ∀ y, F xstar ≤ F y) (hxstar : xstar ∈ X)
    (hX2 : ∃ y ∈ X, y ≠ xstar)
    (gstoch : (Fin nloc → ℝ) → Row → Fin nloc → ℝ)
    (hdrawMean : ∀ x ∈ X, ∀ i,
      finiteUniformExpectation Row (fun r => gstoch x r i) = gradF x i)
    (hdrawVar : ∀ x ∈ X,
      finiteUniformExpectation Row
          (fun r => vecNorm2 (fun i => gstoch x r i - gradF x i) ^ 2) ≤
        σg2 / batch)
    (e : ℕ → SamplePath T Row → Fin nloc → ℝ)
    (hinit : ∀ ω, xhat 0 ω = x0)
    (hstep : ∀ h, h < M → ∀ ω,
      xhat (h + 1) ω =
        fun i =>
          stochasticBlockState (fun t => sgdSampleStep η gstoch (h * s + t))
            s (xhat h) ω i + e h ω i)
    (hXR : ∀ h, h < M → ∀ t, t < s → ∀ ω,
      stochasticBlockState (fun t => sgdSampleStep η gstoch (h * s + t))
        t (xhat h) ω ∈ X)
    (herr : ∀ h, h < M → ∀ ω, vecNorm2 (e h ω) ≤ ρ)
    (headapted : ∀ h, h + 1 < M → DependsOnPrefix ((h + 1) * s) (e h)) :
    expectedSqDist (samplePathExpectation T Row) xhat xstar M ≤
        paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M
      ∧
    (expectedLossGap (samplePathExpectation T Row) F xhat xstar M ≤
        (LF / 2) * expectedSqDist (samplePathExpectation T Row) xhat xstar M
      ∧
    expectedLossGap (samplePathExpectation T Row) F xhat xstar M ≤
        (LF / 2) * paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M) := by
  -- Adaptedness of the outer iterates.
  have hxadapted : ∀ h, h < M → DependsOnPrefix (h * s) (xhat h) := by
    intro h
    induction h with
    | zero =>
        intro _ ω ω' _
        rw [hinit ω, hinit ω']
    | succ h ih =>
        intro hh
        have hhM : h < M := Nat.lt_of_succ_lt hh
        have hblock :=
          stochasticBlockState_sgdSampleStep_dependsOnPrefix η gstoch (h * s)
            (xhat h) (ih hhM) s
        have hlevel : h * s + s = (h + 1) * s := (Nat.succ_mul h s).symm
        rw [hlevel] at hblock
        intro ω ω' hω
        rw [hstep h hhM ω, hstep h hhM ω', hblock ω ω' hω,
          headapted h hh ω ω' hω]
  have hinner : ∀ h, h < M → ∀ t,
      DependsOnPrefix (h * s + t)
        (stochasticBlockState (fun t => sgdSampleStep η gstoch (h * s + t))
          t (xhat h)) :=
    fun h hh t =>
      stochasticBlockState_sgdSampleStep_dependsOnPrefix η gstoch (h * s)
        (xhat h) (hxadapted h hh) t
  have hlevelT : ∀ h, h < M → ∀ t, t < s → h * s + t < T := by
    intro h hh t ht
    have h1 : (h + 1) * s ≤ M * s := Nat.mul_le_mul_right s hh
    have h2 : (h + 1) * s = h * s + s := Nat.succ_mul h s
    omega
  refine casgd_paper_global_finite_horizon_of_optimization_model
    (samplePathExpectation T Row) (samplePathIsExpectation T Row)
    (samplePathConditionalExpectation T Row)
    (samplePathIsConditionalExpectation T Row)
    s M batch η μ σg2 χ ρ LF hη hμ hbatch hLF hηL hχ hρ0 hq1
    F gradF X xhat x0 xstar hSC hSM hmin hxstar hX2
    (fun h t => sgdSampleStep η gstoch (h * s + t))
    (fun h t Y ω0 ω i =>
      gstoch (Y ω0) (samplePathDraw ω (h * s + t)) i - gradF (Y ω0) i)
    e hinit hstep hXR ?_ ?_ ?_ herr
  · -- `hsgdLaw`
    intro h hh t ht ω0
    apply samplePathConditionalExpectation_congr_prefix
    intro ω hω
    have hsame := hinner h hh t ω ω0 hω
    congr 2
    funext i
    show
      stochasticBlockState (fun t => sgdSampleStep η gstoch (h * s + t))
            t (xhat h) ω i
          - η * gstoch
              (stochasticBlockState
                (fun t => sgdSampleStep η gstoch (h * s + t)) t (xhat h) ω)
              (samplePathDraw ω (h * s + t)) i
          - xstar i = _
    rw [hsame]
    ring
  · -- `hunbiased`
    intro h hh t ht ω0 i
    have hx := hXR h hh t ht ω0
    rw [samplePathConditionalExpectation_draw T Row (h * s + t)
      (hlevelT h hh t ht)
      (fun r =>
        gstoch
            (stochasticBlockState
              (fun t => sgdSampleStep η gstoch (h * s + t)) t (xhat h) ω0) r i
          - gradF
              (stochasticBlockState
                (fun t => sgdSampleStep η gstoch (h * s + t)) t (xhat h) ω0) i)
      ω0]
    have hsub : ∀ (a : Row → ℝ) (c : ℝ),
        finiteUniformExpectation Row (fun r => a r - c) =
          finiteUniformExpectation Row a - c := by
      intro a c
      have hfun : (fun r => a r - c) = fun r => a r + (-c) := by
        funext r
        ring
      rw [hfun, finiteUniformExpectation_add, finiteUniformExpectation_const]
      ring
    rw [hsub, hdrawMean _ hx i]
    ring
  · -- `hvar`
    intro h hh t ht ω0
    have hx := hXR h hh t ht ω0
    rw [samplePathConditionalExpectation_draw T Row (h * s + t)
      (hlevelT h hh t ht)
      (fun r =>
        vecNorm2
          (fun i =>
            gstoch
                (stochasticBlockState
                  (fun t => sgdSampleStep η gstoch (h * s + t)) t (xhat h) ω0)
                r i
              - gradF
                  (stochasticBlockState
                    (fun t => sgdSampleStep η gstoch (h * s + t)) t (xhat h)
                    ω0) i) ^ 2)
      ω0]
    exact hdrawVar _ hx

end SStep.CASGD
