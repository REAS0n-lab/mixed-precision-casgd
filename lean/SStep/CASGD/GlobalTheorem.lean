-- SStep/CASGD/GlobalTheorem.lean

import SStep.CASGD.Assembly

/-!
# SGD convergence with a per-block perturbation (Theorem 5.8)

`casgd_paper_global_finite_horizon` proves the two conclusions of Theorem 5.8
for `M` outer iterations of `s` inner steps: the expected-distance bound
Eq. (15) and the final-loss bound. `paperVarianceNeighborhood` and
`paperGlobalDistanceBound` are `ν_s` and the right-hand side of Eq. (15).

The hypotheses differ from those of Theorem 5.8 as follows.

* Expectations are taken through the abstract interfaces `IsExpectation` and
  `IsConditionalExpectation`. `FiniteProbability` constructs an instance.
* The exact block map `Φ_h` is the composition of `s` inner steps. Each inner
  step is required to agree with a mini-batch SGD step `x - η (grad + noise)`
  in the conditional expectation of the squared distance to `x⋆` (`hsgdLaw`).
* Of Assumption 5.5, the proof uses conditional unbiasedness (`hunbiased`), the
  variance bound `σ_F² / b` (`hvar`), and two first-order inequalities at the
  visited iterates (`hstrong`, `hsmooth`), which take the place of strong
  convexity, smoothness, and `η ≤ 1/L_F`. These are hypotheses here.
  `OptimizationModel` replaces `hstrong`, `hsmooth`, and `hloss` by strong
  convexity on `X_R`, smoothness, and `η ≤ 1/L_F`, and `SamplingModel`
  derives `hsgdLaw`, `hunbiased`, and `hvar` for uniform draws with
  replacement.
* The perturbation bound `‖e_h‖₂ ≤ ρ` is a hypothesis for every outcome
  (`herr`). In the paper `ρ` bounds the local radius `ρ_block` of Theorem 5.6;
  `casgd_glm_finite_horizon_mixed_precision` (`GLMConvergence`) takes `ρ` from
  that theorem.
* The inequality `F(x̂_M) - F(x⋆) ≤ (L_F/2) ‖x̂_M - x⋆‖₂²` is a hypothesis
  (`hloss`); `loss_gap_le_of_smooth` (`OptimizationModel`) derives it.
* The initial iterate is deterministic (`hinit`).
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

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

/-- Version of `expected_block_contraction_of_conditional_step_vec` in which the
conditional one-step contraction is assumed only for the inner steps `t < s`
of the block. -/
theorem expected_block_contraction_of_conditional_step_vec_upto
    {Ω : Type} {n : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (CE : ℕ → (Ω → ℝ) → Ω → ℝ) (hCE : IsConditionalExpectation E CE)
    (step : ℕ → (Ω → Fin n → ℝ) → Ω → Fin n → ℝ)
    (xstar : Fin n → ℝ) (a1 c1 : ℝ) (ha1 : 0 ≤ a1)
    (base : ℕ) (X0 : Ω → Fin n → ℝ) (s : ℕ)
    (hstepc : ∀ t, t < s → ∀ ω,
      CE (base + t)
          (fun ω => vecNorm2
            (fun i => stochasticBlockState step (t + 1) X0 ω i - xstar i) ^ 2)
          ω ≤
        a1 * vecNorm2
          (fun i => stochasticBlockState step t X0 ω i - xstar i) ^ 2 + c1) :
    expectedVecSqDist E (stochasticBlockState step s X0) xstar ≤
      a1 ^ s * expectedVecSqDist E X0 xstar
        + (∑ k ∈ Finset.range s, a1 ^ k) * c1 := by
  have haux : ∀ m, m ≤ s →
      expectedVecSqDist E (stochasticBlockState step m X0) xstar ≤
        a1 ^ m * expectedVecSqDist E X0 xstar
          + (∑ k ∈ Finset.range m, a1 ^ k) * c1 := by
    intro m
    induction m with
    | zero =>
        intro _
        simp [stochasticBlockState]
    | succ m ih =>
        intro hm
        have hmlt : m < s := Nat.lt_of_succ_le hm
        have hmle : m ≤ s := Nat.le_trans (Nat.le_succ m) hm
        have hstepBound :
            expectedVecSqDist E (stochasticBlockState step (m + 1) X0) xstar ≤
              a1 * expectedVecSqDist E (stochasticBlockState step m X0) xstar
                + c1 :=
          expected_step_contraction_of_conditional_vec E hE CE hCE (base + m)
            (stochasticBlockState step m X0)
            (stochasticBlockState step (m + 1) X0)
            xstar a1 c1 (hstepc m hmlt)
        calc
          expectedVecSqDist E (stochasticBlockState step (m + 1) X0) xstar
              ≤ a1 * expectedVecSqDist E (stochasticBlockState step m X0) xstar
                  + c1 := hstepBound
          _ ≤ a1 *
                (a1 ^ m * expectedVecSqDist E X0 xstar
                  + (∑ k ∈ Finset.range m, a1 ^ k) * c1)
                + c1 :=
            add_le_add (mul_le_mul_of_nonneg_left (ih hmle) ha1) le_rfl
          _ = a1 ^ (m + 1) * expectedVecSqDist E X0 xstar
                + (∑ k ∈ Finset.range (m + 1), a1 ^ k) * c1 := by
            rw [geom_sum_step]
            ring
  exact haux s le_rfl

/-- SGD convergence with a per-block perturbation (Theorem 5.8, Eq. (15)).

Let `x̂_0 = x0` and `x̂_{h+1} = Φ_h(x̂_h) + e_h` for `h < M`, where `Φ_h` is the
composition of the `s` inner steps `step h t` and `‖e_h‖₂ ≤ ρ` (`herr`).
Suppose that for every `h < M` and `t < s`, with `x` the iterate before inner
step `t`:

* `hsgdLaw`: conditionally on level `h * s + t`, the expected squared distance
  to `x⋆` after the inner step equals that of the SGD step
  `x - η (grad + noise)`;
* `hstrong`, `hsmooth`: `μ ‖x - x⋆‖₂² ≤ ⟨grad, x - x⋆⟩` and
  `η ‖grad‖₂² ≤ ⟨grad, x - x⋆⟩`;
* `hunbiased`, `hvar`: the noise has conditional mean zero and conditional
  second moment at most `σ_F² / b`.

If `0 ≤ 1 - μ η`, `χ > 0`, and `ω = (1 + χ) (1 - μ η)^s < 1`, then

  `E‖x̂_M - x⋆‖₂² ≤ ω^M ‖x0 - x⋆‖₂² + (1 - ω^M) R_χ²`,

and, given `hloss`, `E[F(x̂_M) - F(x⋆)] ≤ (L_F/2) E‖x̂_M - x⋆‖₂²`. The third
conjunct combines the two bounds.

The variables `μ`, `σg2`, `batch`, and `LF` stand for `μ_F`, `σ_F²`, `b`, and
`L_F`, and `nloc` is the dimension of the iterates. All hypotheses are required
only for the executed blocks `h < M`. The module docstring lists the
differences from the hypotheses of Theorem 5.8. -/
theorem casgd_paper_global_finite_horizon
    {Ω : Type} {nloc : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (CE : ℕ → (Ω → ℝ) → Ω → ℝ) (hCE : IsConditionalExpectation E CE)
    (s M batch : ℕ) (η μ σg2 χ ρ LF : ℝ)
    (hη : 0 < η) (hμ : 0 < μ) (hbatch : 0 < batch)
    (ha1 : 0 ≤ 1 - μ * η)
    (hχ : 0 < χ) (hρ0 : 0 ≤ ρ) (hLF0 : 0 ≤ LF)
    (hq1 : (1 + χ) * (1 - μ * η) ^ s < 1)
    (F : (Fin nloc → ℝ) → ℝ)
    (xhat : ℕ → Ω → Fin nloc → ℝ)
    (x0 xstar : Fin nloc → ℝ)
    (step : ℕ → ℕ → (Ω → Fin nloc → ℝ) → Ω → Fin nloc → ℝ)
    (grad : ℕ → ℕ → (Ω → Fin nloc → ℝ) → Ω → Fin nloc → ℝ)
    (noise : ℕ → ℕ → (Ω → Fin nloc → ℝ) →
      Ω → Ω → Fin nloc → ℝ)
    (e : ℕ → Ω → Fin nloc → ℝ)
    (hinit : ∀ ω, xhat 0 ω = x0)
    (hstep : ∀ h, h < M → ∀ ω,
      xhat (h + 1) ω =
        fun i => stochasticBlockState (step h) s (xhat h) ω i + e h ω i)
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
    (herr : ∀ h, h < M → ∀ ω, vecNorm2 (e h ω) ≤ ρ)
    (hloss : ∀ ω,
      F (xhat M ω) - F xstar ≤
        (LF / 2) * vecNorm2 (fun i => xhat M ω i - xstar i) ^ 2) :
    expectedSqDist E xhat xstar M ≤
        paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M
      ∧
    (expectedLossGap E F xhat xstar M ≤
        (LF / 2) * expectedSqDist E xhat xstar M
      ∧
    expectedLossGap E F xhat xstar M ≤
        (LF / 2) * paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M) := by
  have hη0 : 0 ≤ η := le_of_lt hη
  have hμne : μ ≠ 0 := ne_of_gt hμ
  have hηne : η ≠ 0 := ne_of_gt hη
  have hbatchR : (batch : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hbatch)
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
    let X : Ω → Fin nloc → ℝ := stochasticBlockState (step h) t (xhat h)
    let g : Fin nloc → ℝ := grad h t X ω0
    let ξ : Ω → Fin nloc → ℝ := noise h t X ω0
    calc
      CE (h * s + t)
          (fun ω => vecNorm2
            (fun i =>
              stochasticBlockState (step h) (t + 1) (xhat h) ω i - xstar i) ^ 2)
          ω0
          =
        CE (h * s + t)
          (fun ω => vecNorm2
            (fun i => X ω0 i - η * (g i + ξ ω i) - xstar i) ^ 2)
          ω0 := by
            simpa [X, g, ξ] using hsgdLaw h hh t ht ω0
      _ ≤
          (1 - μ * η) * vecNorm2 (fun i => X ω0 i - xstar i) ^ 2
            + η ^ 2 * (σg2 / batch) := by
          exact conditional_sgd_step_contraction_from_unbiased_moments
            CE hCE (h * s + t) η μ (σg2 / batch)
            (X ω0) xstar g ξ ω0 hη0
            (by simpa [X, g] using hstrong h hh t ht ω0)
            (by simpa [X, g] using hsmooth h hh t ht ω0)
            (by
              intro i
              simpa [X, ξ] using hunbiased h hh t ht ω0 i)
            (by simpa [X, ξ] using hvar h hh t ht ω0)
      _ =
          (1 - μ * η) *
              vecNorm2
                (fun i =>
                  stochasticBlockState (step h) t (xhat h) ω0 i - xstar i) ^ 2
            + η ^ 2 * (σg2 / batch) := by
          simp [X]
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
  constructor
  · exact hdistPaper
  · have hlossDistance :=
      expected_loss_gap_le_of_sqdist
        E hE F (xhat M) xstar LF
        (expectedSqDist E xhat xstar M)
        hLF0 hloss le_rfl
    constructor
    · exact hlossDistance
    · exact
        expected_loss_gap_le_of_sqdist
          E hE F (xhat M) xstar LF
          (paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M)
          hLF0 hloss hdistPaper

end SStep.CASGD
