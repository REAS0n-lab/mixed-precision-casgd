-- SStep/CASGD/GlobalTheorem.lean

import SStep.CASGD.Assembly

/-!
# The quantities of Eq. (15) and the block contraction Eq. (24)

* `paperVarianceNeighborhood`, `paperGlobalDistanceBound`: `ν_s` of Theorem 5.8
  and the right-hand side of Eq. (15).
* `expected_block_contraction_of_conditional_step_vec_upto`: the conditional
  one-step contraction of mini-batch SGD, composed over the `s` inner steps of
  a block, gives the block contraction Eq. (24) in expectation.

Expectations are taken through the abstract interfaces `IsExpectation` and
`IsConditionalExpectation`; `FiniteProbability` constructs an instance.
`OptimizationModel`, `SamplingModel`, and `GLMConvergence` state Theorem 5.8.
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

/-- Composition of the conditional one-step contraction over the inner steps
`t < s` of a block, as in Eq. (24). -/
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

end SStep.CASGD
