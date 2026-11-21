import SStep.CASGD.OptimizationModel

/-!
# Theorem 5.8 for mini-batch SGD on uniform draws with replacement

Sampling model of Algorithm 1, line 1. A sample path is a function
`Fin T → Row` with `Row` a finite nonempty type; one draw `r : Row` is one
mini-batch. The expectation is the uniform average over all sample paths, and
the conditional expectation at level `k` keeps the first `k` draws and
averages over the others. Inner step `t` of outer iteration `h` uses draw
number `h * s + t` (`sgdSampleStep`). All sums are finite, so the
measure-theoretic conditional expectation of Mathlib is not used.

Headline result: `casgd_paper_global_finite_horizon_uniform_sampling`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## Uniform expectation on a finite type -/

/-- Uniform average over a finite nonempty type `Ω`. -/
noncomputable def finiteUniformExpectation (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (X : Ω → ℝ) : ℝ :=
  (Fintype.card Ω : ℝ)⁻¹ * ∑ ω : Ω, X ω

theorem finiteUniformExpectation_const (Ω : Type) [Fintype Ω] [Nonempty Ω] (c : ℝ) :
    finiteUniformExpectation Ω (fun _ : Ω => c) = c := by
  simp [finiteUniformExpectation]

theorem finiteUniformExpectation_add (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (X Y : Ω → ℝ) :
    finiteUniformExpectation Ω (fun ω => X ω + Y ω) =
      finiteUniformExpectation Ω X + finiteUniformExpectation Ω Y := by
  unfold finiteUniformExpectation
  rw [Finset.sum_add_distrib, mul_add]

theorem finiteUniformExpectation_const_mul (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (c : ℝ) (X : Ω → ℝ) :
    finiteUniformExpectation Ω (fun ω => c * X ω) = c * finiteUniformExpectation Ω X := by
  unfold finiteUniformExpectation
  rw [← Finset.mul_sum, mul_left_comm]

/-- Monotonicity and linearity in one step: a pointwise bound `X ≤ a Y + c`
gives `E X ≤ a E Y + c`. -/
theorem finiteUniformExpectation_le_affine (Ω : Type) [Fintype Ω] [Nonempty Ω]
    {X Y : Ω → ℝ} (a c : ℝ) (h : ∀ ω, X ω ≤ a * Y ω + c) :
    finiteUniformExpectation Ω X ≤ a * finiteUniformExpectation Ω Y + c := by
  rw [← finiteUniformExpectation_const Ω c, ← finiteUniformExpectation_const_mul,
    ← finiteUniformExpectation_add]
  exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun ω _ => h ω)
    (inv_nonneg.mpr (Nat.cast_nonneg _))

theorem finiteUniformExpectation_equiv (A B : Type)
    [Fintype A] [Nonempty A] [Fintype B] [Nonempty B]
    (e : A ≃ B) (X : B → ℝ) :
    finiteUniformExpectation A (fun a => X (e a)) = finiteUniformExpectation B X := by
  unfold finiteUniformExpectation
  rw [Fintype.card_congr e, Fintype.sum_equiv e (fun a => X (e a)) X fun _ => rfl]

theorem finiteUniformExpectation_product (K S : Type)
    [Fintype K] [Nonempty K] [Fintype S] [Nonempty S]
    (X : K × S → ℝ) :
    finiteUniformExpectation (K × S) X =
      finiteUniformExpectation K (fun k => finiteUniformExpectation S (fun s => X (k, s))) := by
  unfold finiteUniformExpectation
  rw [Fintype.card_prod, Fintype.sum_prod_type, Nat.cast_mul, mul_inv, mul_assoc,
    Finset.mul_sum]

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
          finiteUniformExpectation_equiv _ _ (Equiv.funSplitAt j Row) (fun p => f p.1)
    _ = finiteUniformExpectation Row f := by
          rw [finiteUniformExpectation_product]
          simp only [finiteUniformExpectation_const]

/-! ## Sample paths and conditioning on a prefix -/

/-- A sample path: `T` draws from the finite type `Row`. -/
abbrev SamplePath (T : ℕ) (Row : Type) := Fin T → Row

/-- Uniform average over all sample paths: `T` independent uniform draws with
replacement. -/
noncomputable def samplePathExpectation (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] : (SamplePath T Row → ℝ) → ℝ :=
  finiteUniformExpectation (SamplePath T Row)

/-- Conditional expectation given the first `k` draws, evaluated at `ω0`: the
uniform average of `Y` over the sample paths that take the draws with index
less than `k` from `ω0` and the other draws from an independent sample path
`ω`. The draws of `ω` with index less than `k` are not used, so this is the
uniform average over the draws with index at least `k`. -/
noncomputable def samplePathConditionalExpectation (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] (k : ℕ) (Y : SamplePath T Row → ℝ)
    (ω0 : SamplePath T Row) : ℝ :=
  samplePathExpectation T Row (fun ω => Y (fun t => if (t : ℕ) < k then ω0 t else ω t))

/-- Tower property: `E (E[Y | first k draws]) = E Y`. -/
theorem samplePathConditionalExpectation_tower (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] (k : ℕ) (Y : SamplePath T Row → ℝ) :
    samplePathExpectation T Row (samplePathConditionalExpectation T Row k Y) =
      samplePathExpectation T Row Y := by
  -- Exchanging the draws with index at least `k` of two paths is an involution.
  let swap : SamplePath T Row × SamplePath T Row → SamplePath T Row × SamplePath T Row :=
    fun p => (fun t => if (t : ℕ) < k then p.1 t else p.2 t,
      fun t => if (t : ℕ) < k then p.2 t else p.1 t)
  have hswap : Function.Involutive swap := fun p => by
    ext t <;> by_cases h : (t : ℕ) < k <;> simp [swap, h]
  calc
    samplePathExpectation T Row (samplePathConditionalExpectation T Row k Y)
        = finiteUniformExpectation (SamplePath T Row × SamplePath T Row)
            (fun p => Y (swap p).1) :=
          (finiteUniformExpectation_product _ _ (fun p => Y (swap p).1)).symm
    _ = finiteUniformExpectation (SamplePath T Row × SamplePath T Row) (fun p => Y p.1) :=
          finiteUniformExpectation_equiv _ _ hswap.toPerm (fun p => Y p.1)
    _ = samplePathExpectation T Row Y := by
          rw [finiteUniformExpectation_product]
          simp only [finiteUniformExpectation_const]
          rfl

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
  rw [← finiteUniformExpectation_pi_coordinate (Fin T) Row ⟨k, hk⟩ (fun r => G (Y ω0) r)]
  unfold samplePathConditionalExpectation samplePathExpectation
  congr 1
  funext ω
  have hy := hY (fun t => if (t : ℕ) < k then ω0 t else ω t) ω0 fun t ht => if_pos ht
  simp [samplePathDraw, hk, hy]

/-! ## Mini-batch SGD steps on a sample path -/

/-- Random iterate after `t` inner steps. `step t` maps the random iterate
before inner step `t` to the one after it; all iterates are random variables on
the same sample space. -/
def stochasticBlockState {Ω : Type} {n : ℕ}
    (step : ℕ → (Ω → Fin n → ℝ) → Ω → Fin n → ℝ) :
    ℕ → (Ω → Fin n → ℝ) → Ω → Fin n → ℝ
  | 0, X => X
  | t + 1, X => step t (stochasticBlockState step t X)

/-- The mini-batch SGD step that uses draw number `k`:
`x ↦ x - η gstoch x (ω k)`, applied to a random iterate. -/
noncomputable def sgdSampleStep {T : ℕ} {Row : Type} [Nonempty Row] {n : ℕ}
    (η : ℝ) (gstoch : (Fin n → ℝ) → Row → Fin n → ℝ) (k : ℕ)
    (Y : SamplePath T Row → Fin n → ℝ) : SamplePath T Row → Fin n → ℝ :=
  fun ω i => Y ω i - η * gstoch (Y ω) (samplePathDraw ω k) i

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
  | t + 1 => fun ω ω' h => by
      have hy := stochasticBlockState_sgdSampleStep_dependsOnPrefix η gstoch base Y0
        hY0 t ω ω' fun u hu => h u (Nat.lt_succ_of_lt hu)
      have hd : samplePathDraw ω (base + t) = samplePathDraw ω' (base + t) := by
        by_cases hk : base + t < T
        · simpa [samplePathDraw, hk] using h ⟨base + t, hk⟩ (Nat.lt_succ_self _)
        · simp [samplePathDraw, hk]
      funext i
      simp only [stochasticBlockState, sgdSampleStep, hy, hd]

/-! ## Contraction in expectation -/

/-- Expected squared distance `E‖x̂_h - x⋆‖₂²` of the `h`-th iterate of a random
sequence. -/
noncomputable def expectedSqDist {Ω : Type} {n : ℕ} (E : (Ω → ℝ) → ℝ)
    (xhat : ℕ → Ω → Fin n → ℝ) (xstar : Fin n → ℝ) (h : ℕ) : ℝ :=
  E (fun ω => vecNorm2 (fun i => xhat h ω i - xstar i) ^ 2)

/-- Expected loss gap `E[F(x̂_h) - F(x⋆)]`. -/
noncomputable def expectedLossGap {Ω : Type} {n : ℕ} (E : (Ω → ℝ) → ℝ)
    (F : (Fin n → ℝ) → ℝ) (xhat : ℕ → Ω → Fin n → ℝ)
    (xstar : Fin n → ℝ) (h : ℕ) : ℝ :=
  E (fun ω => F (xhat h ω) - F xstar)

/-- One step of mini-batch SGD, averaged over the draw (Appendix A.4). The
stochastic gradient `gs r` has uniform average `g` (`hmean`) and
`E‖gs r - g‖₂² ≤ V` (`hvar`). If the step with `g` contracts the squared
distance to `x⋆` by the factor `a` (`hdet`), then

  `E‖x - η gs r - x⋆‖₂² ≤ a ‖x - x⋆‖₂² + η² V`.

Under Assumption 5.5, `gradient_step_contract_of_optimization_model` gives
`hdet` with `a = 1 - μ_F η`, and `V = σ_F² / b`. -/
theorem expected_sgd_step_contraction_from_moments {Row : Type} [Fintype Row]
    [Nonempty Row] {n : ℕ} (η a V : ℝ) (x xstar g : Fin n → ℝ)
    (gs : Row → Fin n → ℝ)
    (hdet : vecNorm2 (fun i => x i - η * g i - xstar i) ^ 2 ≤
      a * vecNorm2 (fun i => x i - xstar i) ^ 2)
    (hmean : ∀ i, finiteUniformExpectation Row (fun r => gs r i) = g i)
    (hvar : finiteUniformExpectation Row
      (fun r => vecNorm2 (fun i => gs r i - g i) ^ 2) ≤ V) :
    finiteUniformExpectation Row
        (fun r => vecNorm2 (fun i => x i - η * gs r i - xstar i) ^ 2) ≤
      a * vecNorm2 (fun i => x i - xstar i) ^ 2 + η ^ 2 * V := by
  -- Expansion around `y = x - η g`, with the noise `gs r - g`.
  have hpoint : ∀ r, vecNorm2 (fun i => x i - η * gs r i - xstar i) ^ 2 =
      vecNorm2 (fun i => x i - η * g i - xstar i) ^ 2
        + (-(2 * η) * (∑ i : Fin n, (gs r i - g i) * (x i - η * g i - xstar i))
          + η ^ 2 * vecNorm2 (fun i => gs r i - g i) ^ 2) := by
    intro r
    have h := gradient_step_sq_dist_eq η (fun i => x i - η * g i) xstar
      (fun i => gs r i - g i)
    have hfun : (fun i => x i - η * gs r i - xstar i) =
        fun i => x i - η * g i - η * (gs r i - g i) - xstar i := by
      funext i
      ring
    rw [hfun]
    linarith
  have hcross : ∀ y : Fin n → ℝ, finiteUniformExpectation Row
      (fun r => ∑ i : Fin n, (gs r i - g i) * y i) = 0 := by
    intro y
    have hi : ∀ i, finiteUniformExpectation Row (fun r => (gs r i - g i) * y i) = 0 := by
      intro i
      have hfun : (fun r => (gs r i - g i) * y i) =
          fun r => y i * gs r i + -(g i * y i) := by
        funext r
        ring
      rw [hfun, finiteUniformExpectation_add, finiteUniformExpectation_const_mul,
        finiteUniformExpectation_const, hmean i]
      ring
    unfold finiteUniformExpectation at hi ⊢
    rw [Finset.sum_comm, Finset.mul_sum]
    exact Finset.sum_eq_zero fun i _ => hi i
  simp only [hpoint, finiteUniformExpectation_add, finiteUniformExpectation_const_mul,
    finiteUniformExpectation_const, hcross]
  nlinarith [mul_le_mul_of_nonneg_left hvar (sq_nonneg η)]

/-- Composition of a conditional one-step contraction over the inner steps
`t < s` of a block, as in Eq. (24), stated for the total expectation. With
factor `0 ≤ a₁ < 1` and additive term `c₁` in every step,
`E‖X_s - x⋆‖₂² ≤ a₁^s E‖X_0 - x⋆‖₂² + (1 - a₁^s)/(1 - a₁) c₁`. Inner step `t` is
conditioned on the first `base + t` draws. -/
theorem expected_block_contraction_of_conditional_step_vec_upto {T : ℕ}
    {Row : Type} [Fintype Row] [Nonempty Row] {n : ℕ}
    (step : ℕ → (SamplePath T Row → Fin n → ℝ) → SamplePath T Row → Fin n → ℝ)
    (xstar : Fin n → ℝ) (a1 c1 : ℝ) (ha0 : 0 ≤ a1) (ha1 : a1 < 1)
    (base : ℕ) (X0 : SamplePath T Row → Fin n → ℝ) (s : ℕ)
    (hstepc : ∀ t, t < s → ∀ ω,
      samplePathConditionalExpectation T Row (base + t)
          (fun ω => vecNorm2
            (fun i => stochasticBlockState step (t + 1) X0 ω i - xstar i) ^ 2)
          ω ≤
        a1 * vecNorm2
          (fun i => stochasticBlockState step t X0 ω i - xstar i) ^ 2 + c1) :
    samplePathExpectation T Row (fun ω => vecNorm2
        (fun i => stochasticBlockState step s X0 ω i - xstar i) ^ 2) ≤
      a1 ^ s * samplePathExpectation T Row
          (fun ω => vecNorm2 (fun i => X0 ω i - xstar i) ^ 2)
        + (1 - a1 ^ s) / (1 - a1) * c1 :=
  global_convergence_upto
    (fun t => samplePathExpectation T Row (fun ω => vecNorm2
      (fun i => stochasticBlockState step t X0 ω i - xstar i) ^ 2))
    a1 c1 ha0 ha1 s fun t ht =>
      (samplePathConditionalExpectation_tower T Row (base + t) _).symm.trans_le
        (finiteUniformExpectation_le_affine _ a1 c1 (hstepc t ht))

/-! ## The convergence bound -/

/-- SGD convergence with a per-block perturbation (Theorem 5.8, Eq. (15)) for
mini-batch SGD on independent uniform draws with replacement (Algorithm 1,
line 1).

The sample space consists of the sample paths of `T ≥ M s` draws from `Row`,
with the uniform average as expectation; `gstoch x r` is the mini-batch
gradient at `x` for the draw `r`, and inner step `t` of outer iteration `h` is
`x ↦ x - η gstoch x (ω (h * s + t))`. Let `x̂_0 = x0` and
`x̂_{h+1} = Φ_h(x̂_h) + e_h` for `h < M`, where `Φ_h` is the composition of the
`s` inner steps of block `h`. Suppose:

* `hSC`, `hSM`, `hmin`, `hxstar`: `F` is `μ`-strongly convex on `X` and
  `LF`-smooth in first-order form with respect to `gradF`, and `xstar ∈ X`
  minimizes `F` over `ℝⁿ` (Assumption 5.5);
* `hX2`: `X` contains a point other than `xstar`, which holds when `xstar` is
  an interior point of `X_R` and `n ≥ 1`;
* `hηL`: `η ≤ 1/L_F`;
* `hdrawMean`, `hdrawVar`: for `x ∈ X`, the uniform average over `r : Row` of
  `gstoch x r` is `gradF x`, and that of `‖gstoch x r - gradF x‖₂²` is at most
  `σ_F² / b` (unbiasedness and variance bound of Assumption 5.5);
* `hXR`: for `h < M` and `t < s`, the iterate before inner step `t` of block
  `h` lies in `X` (Assumption 5.4 for the exact inner iterates);
* `herr`: `‖e_h‖₂ ≤ ρ` for `h < M`;
* `hinit`, `headapted`: `x̂_0` is deterministic and, for `h + 1 < M`, `e_h`
  depends only on the first `(h + 1) s` draws, the draws of blocks `0` to `h`.
  This makes `x̂_h` a function of the first `h s` draws for `h < M`, which is
  the measurability of `x̂_h` used in Appendix A.4. The perturbation of the last
  block is not restricted.

If `χ > 0` and `ω = (1 + χ) (1 - μ η)^s < 1`, then

  `E‖x̂_M - x⋆‖₂² ≤ ω^M ‖x0 - x⋆‖₂² + (1 - ω^M) R_χ²`

and `E[F(x̂_M) - F(x⋆)] ≤ (L_F/2) E‖x̂_M - x⋆‖₂²`; the third conjunct combines
the two bounds. The bounds `hXR` and `herr`, which Assumption 5.4 and
Theorem 5.8 assume almost surely, are required for every sample path. -/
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
  have hxadapted : ∀ h, h < M → DependsOnPrefix (h * s) (xhat h) := by
    intro h
    induction h with
    | zero =>
        intro _ ω ω' _
        rw [hinit ω, hinit ω']
    | succ h ih =>
        intro hh ω ω' hω
        have hhM : h < M := Nat.lt_of_succ_lt hh
        have hΦ := stochasticBlockState_sgdSampleStep_dependsOnPrefix η gstoch
          (h * s) (xhat h) (ih hhM) s
        rw [← Nat.succ_mul] at hΦ
        rw [hstep h hhM ω, hstep h hhM ω', hΦ ω ω' hω, headapted h hh ω ω' hω]
  have hlevelT : ∀ h, h < M → ∀ t, t < s → h * s + t < T := by
    intro h hh t ht
    have h1 : (h + 1) * s ≤ M * s := Nat.mul_le_mul_right s hh
    rw [Nat.succ_mul] at h1
    omega
  have ha1 : 1 - μ * η < 1 := by linarith [mul_pos hμ hη]
  have ha0 : 0 ≤ 1 - μ * η := by
    obtain ⟨y, hy, hyne⟩ := hX2
    have hpos : 0 < vecNorm2 (fun i => y i - xstar i) :=
      (vecNorm2_nonneg _).lt_of_ne' fun h0 =>
        hyne (funext fun i => sub_eq_zero.mp ((vecNorm2_eq_zero_iff _).mp h0 i))
    exact nonneg_of_mul_nonneg_left
      ((sq_nonneg _).trans (gradient_step_contract_of_optimization_model F gradF X
        xstar η μ LF hη.le hLF hηL hSC hSM hmin hxstar y hy)) (pow_pos hpos 2)
  have hχ1 : 0 ≤ 1 + χ := by positivity
  have hnu : (1 - (1 - μ * η) ^ s) / (1 - (1 - μ * η)) * (η ^ 2 * (σg2 / batch)) =
      paperVarianceNeighborhood μ η σg2 batch s := by
    have hb : (batch : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hbatch.ne'
    unfold paperVarianceNeighborhood
    field_simp
    ring
  have hblock : ∀ h, h < M →
      samplePathExpectation T Row (fun ω => vecNorm2 (fun i =>
        stochasticBlockState (fun t => sgdSampleStep η gstoch (h * s + t))
          s (xhat h) ω i - xstar i) ^ 2) ≤
        (1 - μ * η) ^ s * expectedSqDist (samplePathExpectation T Row) xhat xstar h
          + paperVarianceNeighborhood μ η σg2 batch s := by
    intro h hh
    rw [← hnu]
    refine expected_block_contraction_of_conditional_step_vec_upto
      (fun t => sgdSampleStep η gstoch (h * s + t)) xstar (1 - μ * η)
      (η ^ 2 * (σg2 / batch)) ha0 ha1 (h * s) (xhat h) s fun t ht ω0 => ?_
    have hx := hXR h hh t ht ω0
    have hprefix := stochasticBlockState_sgdSampleStep_dependsOnPrefix η gstoch
      (h * s) (xhat h) (hxadapted h hh) t
    refine (samplePathConditionalExpectation_adapted_draw T Row (h * s + t)
      (hlevelT h hh t ht) _ hprefix
      (fun x r => vecNorm2 (fun i => x i - η * gstoch x r i - xstar i) ^ 2)
      ω0).trans_le ?_
    exact expected_sgd_step_contraction_from_moments η (1 - μ * η) (σg2 / batch) _
      xstar _ _
      (gradient_step_contract_of_optimization_model F gradF X xstar η μ LF
        hη.le hLF hηL hSC hSM hmin hxstar _ hx)
      (hdrawMean _ hx) (hdrawVar _ hx)
  have hrec : ∀ h, h < M →
      expectedSqDist (samplePathExpectation T Row) xhat xstar (h + 1) ≤
        (1 + χ) * (1 - μ * η) ^ s
            * expectedSqDist (samplePathExpectation T Row) xhat xstar h
          + ((1 + χ) * paperVarianceNeighborhood μ η σg2 batch s
            + (1 + χ⁻¹) * ρ ^ 2) := by
    intro h hh
    have hpoint : ∀ ω, vecNorm2 (fun i => xhat (h + 1) ω i - xstar i) ^ 2 ≤
        (1 + χ) * vecNorm2 (fun i =>
          stochasticBlockState (fun t => sgdSampleStep η gstoch (h * s + t))
            s (xhat h) ω i - xstar i) ^ 2 + (1 + χ⁻¹) * ρ ^ 2 := by
      intro ω
      have hfun : (fun i => xhat (h + 1) ω i - xstar i) = fun i =>
          stochasticBlockState (fun t => sgdSampleStep η gstoch (h * s + t))
            s (xhat h) ω i - xstar i + e h ω i := by
        funext i
        rw [hstep h hh ω]
        ring
      have he : vecNorm2 (e h ω) ^ 2 ≤ ρ ^ 2 := by
        nlinarith [herr h hh ω, vecNorm2_nonneg (e h ω), hρ0]
      have hχi : 0 ≤ 1 + χ⁻¹ := by positivity
      rw [hfun]
      linarith [young_sq_vec (fun i =>
        stochasticBlockState (fun t => sgdSampleStep η gstoch (h * s + t))
          s (xhat h) ω i - xstar i) (e h ω) χ hχ, mul_le_mul_of_nonneg_left he hχi]
    have h1 := finiteUniformExpectation_le_affine _ _ _ hpoint
    have h2 := mul_le_mul_of_nonneg_left (hblock h hh) hχ1
    unfold expectedSqDist samplePathExpectation at h2 ⊢
    linarith
  have hinit0 : expectedSqDist (samplePathExpectation T Row) xhat xstar 0 =
      vecNorm2 (fun i => x0 i - xstar i) ^ 2 := by
    simp only [expectedSqDist, hinit]
    exact finiteUniformExpectation_const _ _
  have hdist : expectedSqDist (samplePathExpectation T Row) xhat xstar M ≤
      paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M := by
    have h := global_convergence_upto
      (expectedSqDist (samplePathExpectation T Row) xhat xstar) _ _
      (mul_nonneg hχ1 (pow_nonneg ha0 s)) hq1 M hrec
    rwa [hinit0] at h
  have hloss : expectedLossGap (samplePathExpectation T Row) F xhat xstar M ≤
      (LF / 2) * expectedSqDist (samplePathExpectation T Row) xhat xstar M :=
    (finiteUniformExpectation_le_affine _ (LF / 2) 0 fun ω => by
      rw [add_zero]
      exact loss_gap_le_of_smooth F gradF xstar LF hLF hSM hmin (xhat M ω)).trans_eq
      (add_zero _)
  exact ⟨hdist, hloss,
    hloss.trans (mul_le_mul_of_nonneg_left hdist (by positivity))⟩

end SStep.CASGD
