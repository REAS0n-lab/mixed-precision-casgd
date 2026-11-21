-- SStep/CASGD/FiniteProbability.lean

import SStep.CASGD.GlobalTheorem

/-!
# A finite probability model for the expectation interfaces

`IsExpectation` (module `GlobalConvergence`) and `IsConditionalExpectation`
(module `Assembly`) are abstract. This module constructs an instance of both
for the sampling model of Algorithm 1, line 1: independent uniform draws with
replacement from a finite set.

A sample path is a function `Fin T → Row` with `Row` a finite nonempty type.
The expectation is the uniform average over all paths. The conditional
expectation at level `k` keeps the first `k` draws and averages uniformly over
the remaining `T - k`. With `Row` the type of mini-batches (`b` row indices)
and `T = M s`, level `h s + t` is the information available before inner step
`t` of outer iteration `h`, which is the level used in
`casgd_paper_global_finite_horizon`.

Main results:

* `samplePathIsExpectation`, `samplePathIsConditionalExpectation`: the two
  interfaces hold for this model.
* `casgd_paper_global_finite_horizon_sample_paths`: the convergence bound of
  Theorem 5.8 stated for this model.

The module shows that the expectation interfaces are satisfiable. The
hypotheses of the convergence theorem on the iteration (`hsgdLaw`, `hstrong`,
`hsmooth`, `hunbiased`, `hvar`) remain hypotheses here; `SamplingModel`
derives them for mini-batch SGD on this model. All sums are finite, so the
measure-theoretic conditional expectation of Mathlib is not used.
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
  unfold finiteUniformExpectation
  rw [Finset.sum_const, Finset.card_univ]
  have hcard_nat : Fintype.card Ω ≠ 0 := Fintype.card_ne_zero
  have hcard : (Fintype.card Ω : ℝ) ≠ 0 := by exact_mod_cast hcard_nat
  field_simp [hcard]
  simp [nsmul_eq_mul]

theorem finiteUniformExpectation_add (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (X Y : Ω → ℝ) :
    finiteUniformExpectation Ω (fun ω => X ω + Y ω) =
      finiteUniformExpectation Ω X + finiteUniformExpectation Ω Y := by
  unfold finiteUniformExpectation
  rw [Finset.sum_add_distrib]
  ring

theorem finiteUniformExpectation_const_mul (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (c : ℝ) (X : Ω → ℝ) :
    finiteUniformExpectation Ω (fun ω => c * X ω) = c * finiteUniformExpectation Ω X := by
  unfold finiteUniformExpectation
  rw [← Finset.mul_sum]
  ring

theorem finiteUniformExpectation_mono (Ω : Type) [Fintype Ω] [Nonempty Ω]
    {X Y : Ω → ℝ} (h : ∀ ω, X ω ≤ Y ω) :
    finiteUniformExpectation Ω X ≤ finiteUniformExpectation Ω Y := by
  unfold finiteUniformExpectation
  exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum (fun ω _ => h ω))
    (inv_nonneg.mpr (by positivity))

/-- The uniform average over a finite nonempty type satisfies `IsExpectation`. -/
noncomputable def finiteUniformIsExpectation (Ω : Type) [Fintype Ω] [Nonempty Ω] :
    IsExpectation (finiteUniformExpectation Ω) where
  mono := by intro X Y h; exact finiteUniformExpectation_mono Ω h
  add := by intro X Y; exact finiteUniformExpectation_add Ω X Y
  const_mul := by intro c X; exact finiteUniformExpectation_const_mul Ω c X
  const := by intro c; exact finiteUniformExpectation_const Ω c

theorem finiteUniformExpectation_equiv (A B : Type)
    [Fintype A] [Nonempty A] [Fintype B] [Nonempty B]
    (e : A ≃ B) (X : B → ℝ) :
    finiteUniformExpectation A (fun a => X (e a)) = finiteUniformExpectation B X := by
  unfold finiteUniformExpectation
  have hcard : Fintype.card A = Fintype.card B := Fintype.card_congr e
  have hsum : (∑ a : A, X (e a)) = ∑ b : B, X b := by
    simpa using (Fintype.sum_equiv e (fun a => X (e a)) X (by intro a; rfl))
  rw [hcard, hsum]

/-! ## Conditional expectation from a split into two coordinates -/

/-- Conditional expectation on a finite product `K × S` given the first
coordinate: the uniform average over the second coordinate. -/
noncomputable def finiteProductConditionalExpectation (K S : Type)
    [Fintype K] [Nonempty K] [Fintype S] [Nonempty S]
    (X : K × S → ℝ) : K × S → ℝ :=
  fun ω => finiteUniformExpectation S (fun s => X (ω.1, s))

theorem finiteUniformExpectation_product (K S : Type)
    [Fintype K] [Nonempty K] [Fintype S] [Nonempty S]
    (X : K × S → ℝ) :
    finiteUniformExpectation (K × S) X =
      finiteUniformExpectation K (fun k => finiteUniformExpectation S (fun s => X (k, s))) := by
  unfold finiteUniformExpectation
  rw [Fintype.card_prod]
  rw [Fintype.sum_prod_type]
  rw [← Finset.mul_sum]
  have hK_nat : Fintype.card K ≠ 0 := Fintype.card_ne_zero
  have hS_nat : Fintype.card S ≠ 0 := Fintype.card_ne_zero
  have hK : (Fintype.card K : ℝ) ≠ 0 := by exact_mod_cast hK_nat
  have hS : (Fintype.card S : ℝ) ≠ 0 := by exact_mod_cast hS_nat
  have hKS :
      ((Fintype.card K * Fintype.card S : ℕ) : ℝ) =
        (Fintype.card K : ℝ) * (Fintype.card S : ℝ) := by
    norm_num
  rw [hKS]
  field_simp [hK, hS]

theorem finiteProductConditionalExpectation_tower (K S : Type)
    [Fintype K] [Nonempty K] [Fintype S] [Nonempty S]
    (X : K × S → ℝ) :
    finiteUniformExpectation (K × S) (finiteProductConditionalExpectation K S X) =
      finiteUniformExpectation (K × S) X := by
  rw [finiteUniformExpectation_product K S (finiteProductConditionalExpectation K S X)]
  rw [finiteUniformExpectation_product K S X]
  unfold finiteProductConditionalExpectation
  congr 1
  funext k
  exact finiteUniformExpectation_const S (finiteUniformExpectation S fun s => X (k, s))

/-- Conditional expectation on `Ω` given, at each level `k`, the first component
of an equivalence `Ω ≃ K k × S k`: the second component is averaged uniformly. -/
noncomputable def finiteSplitConditionalExpectation {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (K S : ℕ → Type) [∀ k, Fintype (K k)] [∀ k, Nonempty (K k)]
    [∀ k, Fintype (S k)] [∀ k, Nonempty (S k)]
    (split : ∀ k, Ω ≃ K k × S k) :
    ℕ → (Ω → ℝ) → Ω → ℝ :=
  fun k X ω =>
    finiteProductConditionalExpectation (K k) (S k)
      (fun ks => X ((split k).symm ks)) (split k ω)

theorem finiteSplitConditionalExpectation_tower {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (K S : ℕ → Type) [∀ k, Fintype (K k)] [∀ k, Nonempty (K k)]
    [∀ k, Fintype (S k)] [∀ k, Nonempty (S k)]
    (split : ∀ k, Ω ≃ K k × S k) (k : ℕ) (X : Ω → ℝ) :
    finiteUniformExpectation Ω (finiteSplitConditionalExpectation K S split k X) =
      finiteUniformExpectation Ω X := by
  unfold finiteSplitConditionalExpectation
  calc
    finiteUniformExpectation Ω
        (fun ω => finiteProductConditionalExpectation (K k) (S k)
          (fun ks => X ((split k).symm ks)) (split k ω))
        = finiteUniformExpectation (K k × S k)
          (finiteProductConditionalExpectation (K k) (S k)
            (fun ks => X ((split k).symm ks))) :=
          finiteUniformExpectation_equiv Ω (K k × S k) (split k) _
    _ = finiteUniformExpectation (K k × S k) (fun ks => X ((split k).symm ks)) :=
          finiteProductConditionalExpectation_tower (K k) (S k) _
    _ = finiteUniformExpectation Ω X := by
          simpa using finiteUniformExpectation_equiv (K k × S k) Ω (split k).symm X

theorem finiteSplitConditionalExpectation_mono {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (K S : ℕ → Type) [∀ k, Fintype (K k)] [∀ k, Nonempty (K k)]
    [∀ k, Fintype (S k)] [∀ k, Nonempty (S k)]
    (split : ∀ k, Ω ≃ K k × S k) (k : ℕ) {X Y : Ω → ℝ}
    (h : ∀ ω, X ω ≤ Y ω) :
    ∀ ω, finiteSplitConditionalExpectation K S split k X ω ≤
      finiteSplitConditionalExpectation K S split k Y ω := by
  intro ω
  unfold finiteSplitConditionalExpectation finiteProductConditionalExpectation
  exact finiteUniformExpectation_mono (S k)
    (fun s => h ((split k).symm ((split k ω).1, s)))

/-- The conditional expectation of a family of splits satisfies
`IsConditionalExpectation` with respect to the uniform average on `Ω`. -/
noncomputable def finiteSplitIsConditionalExpectation {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (K S : ℕ → Type) [∀ k, Fintype (K k)] [∀ k, Nonempty (K k)]
    [∀ k, Fintype (S k)] [∀ k, Nonempty (S k)]
    (split : ∀ k, Ω ≃ K k × S k) :
    IsConditionalExpectation (finiteUniformExpectation Ω)
      (finiteSplitConditionalExpectation K S split) where
  tower := by intro k X; exact finiteSplitConditionalExpectation_tower K S split k X
  mono := by intro k X Y h; exact finiteSplitConditionalExpectation_mono K S split k h
  add := by
    intro k X Y
    funext ω
    unfold finiteSplitConditionalExpectation finiteProductConditionalExpectation
    rw [finiteUniformExpectation_add]
  const_mul := by
    intro k c X
    funext ω
    unfold finiteSplitConditionalExpectation finiteProductConditionalExpectation
    rw [finiteUniformExpectation_const_mul]
  const := by
    intro k c
    funext ω
    unfold finiteSplitConditionalExpectation finiteProductConditionalExpectation
    rw [finiteUniformExpectation_const]

/-! ## Sample paths and the filtration by prefixes -/

/-- A sample path: `T` draws from the finite type `Row`. -/
abbrev SamplePath (T : ℕ) (Row : Type) := Fin T → Row

/-- The draws with index less than `k`, known at level `k`. -/
abbrev SamplePrefix (T : ℕ) (Row : Type) (k : ℕ) := {t : Fin T // (t : ℕ) < k} → Row

/-- The draws with index at least `k`, averaged over at level `k`. -/
abbrev SampleSuffix (T : ℕ) (Row : Type) (k : ℕ) := {t : Fin T // ¬ (t : ℕ) < k} → Row

/-- A sample path is the pair of its prefix and its suffix at level `k`. -/
def samplePathSplit (T : ℕ) (Row : Type) (k : ℕ) :
    SamplePath T Row ≃ SamplePrefix T Row k × SampleSuffix T Row k where
  toFun ω :=
    (fun t => ω t.1, fun t => ω t.1)
  invFun ps :=
    fun t => if h : (t : ℕ) < k then ps.1 ⟨t, h⟩ else ps.2 ⟨t, h⟩
  left_inv ω := by
    funext t
    by_cases h : (t : ℕ) < k <;> simp [h]
  right_inv ps := by
    apply Prod.ext
    · funext t
      simp [t.2]
    · funext t
      simp [t.2]

/-- Uniform average over all sample paths: `T` independent uniform draws with
replacement. -/
noncomputable def samplePathExpectation (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] : (SamplePath T Row → ℝ) → ℝ :=
  finiteUniformExpectation (SamplePath T Row)

/-- Conditional expectation given the first `k` draws: the uniform average over
the remaining draws. -/
noncomputable def samplePathConditionalExpectation (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] :
    ℕ → (SamplePath T Row → ℝ) → SamplePath T Row → ℝ :=
  finiteSplitConditionalExpectation
    (fun k => SamplePrefix T Row k) (fun k => SampleSuffix T Row k)
    (samplePathSplit T Row)

theorem samplePathIsExpectation (T : ℕ) (Row : Type) [Fintype Row] [Nonempty Row] :
    IsExpectation (samplePathExpectation T Row) :=
  finiteUniformIsExpectation (SamplePath T Row)

theorem samplePathIsConditionalExpectation (T : ℕ) (Row : Type)
    [Fintype Row] [Nonempty Row] :
    IsConditionalExpectation (samplePathExpectation T Row)
      (samplePathConditionalExpectation T Row) :=
  finiteSplitIsConditionalExpectation
    (fun k => SamplePrefix T Row k) (fun k => SampleSuffix T Row k)
    (samplePathSplit T Row)

/-- The convergence bound of Theorem 5.8 for sample paths:
`casgd_paper_global_finite_horizon` with the uniform average over `T` draws as
the expectation and conditioning on the first `h * s + t` draws at inner step
`t` of outer iteration `h`. The hypotheses on the iteration are those of
`casgd_paper_global_finite_horizon` and are not derived here. -/
theorem casgd_paper_global_finite_horizon_sample_paths
    {Row : Type} [Fintype Row] [Nonempty Row] {nloc : ℕ} (T : ℕ)
    (s M batch : ℕ) (η μ σg2 χ ρ LF : ℝ)
    (hη : 0 < η) (hμ : 0 < μ) (hbatch : 0 < batch)
    (ha1 : 0 ≤ 1 - μ * η)
    (hχ : 0 < χ) (hρ0 : 0 ≤ ρ) (hLF0 : 0 ≤ LF)
    (hq1 : (1 + χ) * (1 - μ * η) ^ s < 1)
    (F : (Fin nloc → ℝ) → ℝ)
    (xhat : ℕ → SamplePath T Row → Fin nloc → ℝ)
    (x0 xstar : Fin nloc → ℝ)
    (step : ℕ → ℕ → (SamplePath T Row → Fin nloc → ℝ) → SamplePath T Row → Fin nloc → ℝ)
    (grad : ℕ → ℕ → (SamplePath T Row → Fin nloc → ℝ) → SamplePath T Row → Fin nloc → ℝ)
    (noise : ℕ → ℕ → (SamplePath T Row → Fin nloc → ℝ) →
      SamplePath T Row → SamplePath T Row → Fin nloc → ℝ)
    (e : ℕ → SamplePath T Row → Fin nloc → ℝ)
    (hinit : ∀ ω, xhat 0 ω = x0)
    (hstep : ∀ h, h < M → ∀ ω,
      xhat (h + 1) ω =
        fun i => stochasticBlockState (step h) s (xhat h) ω i + e h ω i)
    (hsgdLaw : ∀ h, h < M → ∀ t, t < s → ∀ ω0,
      samplePathConditionalExpectation T Row (h * s + t)
          (fun ω => vecNorm2
            (fun i =>
              stochasticBlockState (step h) (t + 1) (xhat h) ω i - xstar i) ^ 2)
          ω0 =
        samplePathConditionalExpectation T Row (h * s + t)
          (fun ω => vecNorm2
            (fun i =>
              stochasticBlockState (step h) t (xhat h) ω0 i
                - η *
                    (grad h t (stochasticBlockState (step h) t (xhat h)) ω0 i
                      + noise h t (stochasticBlockState (step h) t (xhat h))
                          ω0 ω i)
                - xstar i) ^ 2)
          ω0)
    (hstrong : ∀ h, h < M → ∀ t, t < s → ∀ ω0,
      μ * vecNorm2
          (fun i =>
            stochasticBlockState (step h) t (xhat h) ω0 i - xstar i) ^ 2 ≤
        ∑ i : Fin nloc,
          grad h t (stochasticBlockState (step h) t (xhat h)) ω0 i *
            (stochasticBlockState (step h) t (xhat h) ω0 i - xstar i))
    (hsmooth : ∀ h, h < M → ∀ t, t < s → ∀ ω0,
      η * vecNorm2
          (grad h t (stochasticBlockState (step h) t (xhat h)) ω0) ^ 2 ≤
        ∑ i : Fin nloc,
          grad h t (stochasticBlockState (step h) t (xhat h)) ω0 i *
            (stochasticBlockState (step h) t (xhat h) ω0 i - xstar i))
    (hunbiased : ∀ h, h < M → ∀ t, t < s → ∀ ω0 i,
      samplePathConditionalExpectation T Row (h * s + t)
          (fun ω =>
            noise h t (stochasticBlockState (step h) t (xhat h)) ω0 ω i)
          ω0 = 0)
    (hvar : ∀ h, h < M → ∀ t, t < s → ∀ ω0,
      samplePathConditionalExpectation T Row (h * s + t)
          (fun ω =>
            vecNorm2
              (noise h t (stochasticBlockState (step h) t (xhat h)) ω0 ω) ^ 2)
          ω0 ≤ σg2 / batch)
    (herr : ∀ h, h < M → ∀ ω, vecNorm2 (e h ω) ≤ ρ)
    (hloss : ∀ ω,
      F (xhat M ω) - F xstar ≤
        (LF / 2) * vecNorm2 (fun i => xhat M ω i - xstar i) ^ 2) :
    expectedSqDist (samplePathExpectation T Row) xhat xstar M ≤
        paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M
      ∧
    (expectedLossGap (samplePathExpectation T Row) F xhat xstar M ≤
        (LF / 2) * expectedSqDist (samplePathExpectation T Row) xhat xstar M
      ∧
    expectedLossGap (samplePathExpectation T Row) F xhat xstar M ≤
        (LF / 2) * paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M) :=
  casgd_paper_global_finite_horizon
    (samplePathExpectation T Row) (samplePathIsExpectation T Row)
    (samplePathConditionalExpectation T Row) (samplePathIsConditionalExpectation T Row)
    s M batch η μ σg2 χ ρ LF hη hμ hbatch ha1 hχ hρ0 hLF0 hq1
    F xhat x0 xstar step grad noise e
    hinit hstep hsgdLaw hstrong hsmooth hunbiased hvar herr hloss

end SStep.CASGD
