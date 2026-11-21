-- SStep/CASGD/Assembly.lean

import SStep.CASGD.GlobalConvergence
import LeanFpAnalysis.FP.Analysis.MatrixAlgebra

/-!
# The contraction steps behind Theorem 5.8

## Main results

* `young_sq_vec`: Young's inequality
  `‖x + y‖₂² ≤ (1 + χ) ‖x‖₂² + (1 + χ⁻¹) ‖y‖₂²`.
* `gradient_step_contract_of_strong_smooth`,
  `expected_sgd_step_contraction_from_moments`: the one-step contraction of
  mini-batch SGD with factor `1 - μ_F η` and additive term `η² σ_F² / b`.
* `IsConditionalExpectation` and the `conditional_*` theorems: the same step
  under conditioning, and the tower property.
* `paper_nu_s_eq_geometric_variance`: the closed form of `ν_s`.
* `casgd_global_convergence_expected_vec_finite_horizon`: the expected-distance
  bound Eq. (15) from a block contraction and a second-moment bound on the
  perturbation, for the blocks `h < M`.
* `expected_loss_gap_le_of_sqdist`: the final-loss bound of Theorem 5.8.

`GlobalTheorem.lean` combines these results into the statement that corresponds
to Theorem 5.8. This file does not assemble a local error bound; Theorem 5.6 is
proved in `MixedPrecisionTheorem`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## Young's inequality -/

/-- Young's inequality in the 2-norm with parameter `χ > 0`:
`‖x + y‖₂² ≤ (1 + χ) ‖x‖₂² + (1 + χ⁻¹) ‖y‖₂²`. Appendix A.4 applies it to
`Φ_h(x̂_h) - x⋆` and `e_h`. -/
theorem young_sq_vec {n : ℕ} (x y : Fin n → ℝ) (χ : ℝ) (hχ : 0 < χ) :
    vecNorm2 (fun i => x i + y i) ^ 2 ≤
      (1 + χ) * vecNorm2 x ^ 2 + (1 + χ⁻¹) * vecNorm2 y ^ 2 := by
  have hexp : vecNorm2Sq (fun i => x i + y i)
      = vecNorm2Sq x + 2 * (∑ i, x i * y i) + vecNorm2Sq y := by
    simp only [vecNorm2Sq, Finset.mul_sum]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl; intro i _; ring
  have hcs : ∑ i, x i * y i ≤ vecNorm2 x * vecNorm2 y :=
    le_trans (le_abs_self _) (abs_vecInnerProduct_le_vecNorm2_mul x y)
  have hamgm : 2 * (vecNorm2 x * vecNorm2 y) ≤
      χ * vecNorm2Sq x + χ⁻¹ * vecNorm2Sq y := by
    rw [← vecNorm2_sq x, ← vecNorm2_sq y]
    have hkey : χ * vecNorm2 x ^ 2 + χ⁻¹ * vecNorm2 y ^ 2
        - 2 * (vecNorm2 x * vecNorm2 y) = χ⁻¹ * (vecNorm2 y - χ * vecNorm2 x) ^ 2 := by
      field_simp; ring
    have hnn : 0 ≤ χ⁻¹ * (vecNorm2 y - χ * vecNorm2 x) ^ 2 :=
      mul_nonneg (le_of_lt (inv_pos.mpr hχ)) (sq_nonneg _)
    linarith [hkey, hnn]
  rw [vecNorm2_sq, vecNorm2_sq, vecNorm2_sq, hexp]
  nlinarith [hcs, hamgm]

/-! ## Expected squared distance -/

/-- Expected squared distance `E‖x̂_h - x⋆‖₂²` of the `h`-th iterate of a random
sequence. -/
noncomputable def expectedSqDist {Ω : Type} {n : ℕ} (E : (Ω → ℝ) → ℝ)
    (xhat : ℕ → Ω → Fin n → ℝ) (xstar : Fin n → ℝ) (h : ℕ) : ℝ :=
  E (fun ω => vecNorm2 (fun i => xhat h ω i - xstar i) ^ 2)

/-- Expected squared distance `E‖X - x⋆‖₂²` of a random vector `X`. -/
noncomputable def expectedVecSqDist {Ω : Type} {n : ℕ} (E : (Ω → ℝ) → ℝ)
    (X : Ω → Fin n → ℝ) (xstar : Fin n → ℝ) : ℝ :=
  E (fun ω => vecNorm2 (fun i => X ω i - xstar i) ^ 2)

/-! ## One-step contraction of mini-batch SGD -/

/-- Contraction of one exact gradient step. If the vector `g` (`grad`)
satisfies

  `μ ‖x - x⋆‖₂² ≤ ⟨g, x - x⋆⟩`  and  `η ‖g‖₂² ≤ ⟨g, x - x⋆⟩`

with `η ≥ 0`, then `‖x - η g - x⋆‖₂² ≤ (1 - μ η) ‖x - x⋆‖₂²`.

For `g = ∇F(x)` and `∇F(x⋆) = 0`, the first inequality is strong monotonicity
of `∇F` with modulus `μ_F`, and the second is co-coercivity of the gradient of
a convex `L_F`-smooth function when `η ≤ 1/L_F`. Both are hypotheses here.
Appendix A.4 reaches the same factor `1 - μ_F η` through function-value
inequalities; `gradient_step_contract_of_optimization_model`
(`OptimizationModel`) follows that route from Assumption 5.5. -/
theorem gradient_step_contract_of_strong_smooth {n : ℕ}
    (η μ : ℝ) (x xstar grad : Fin n → ℝ)
    (hη0 : 0 ≤ η)
    (hstrong : μ * vecNorm2 (fun i => x i - xstar i) ^ 2 ≤
      ∑ i : Fin n, grad i * (x i - xstar i))
    (hsmooth : η * vecNorm2 grad ^ 2 ≤
      ∑ i : Fin n, grad i * (x i - xstar i)) :
    vecNorm2 (fun i => x i - η * grad i - xstar i) ^ 2 ≤
      (1 - μ * η) * vecNorm2 (fun i => x i - xstar i) ^ 2 := by
  let d : Fin n → ℝ := fun i => x i - xstar i
  have hshape :
      (fun i : Fin n => x i - η * grad i - xstar i) =
        fun i => d i - η * grad i := by
    funext i
    dsimp [d]
    ring
  have hexp :
      vecNorm2 (fun i : Fin n => d i - η * grad i) ^ 2 =
        vecNorm2 d ^ 2
          - 2 * η * (∑ i : Fin n, grad i * d i)
          + η ^ 2 * vecNorm2 grad ^ 2 := by
    rw [vecNorm2_sq, vecNorm2_sq, vecNorm2_sq]
    dsimp [vecNorm2Sq]
    calc
      ∑ i : Fin n, (d i - η * grad i) ^ 2
          = ∑ i : Fin n,
              ((d i) ^ 2 + (-(2 * η)) * (grad i * d i) + η ^ 2 * (grad i) ^ 2) := by
              apply Finset.sum_congr rfl
              intro i _
              ring
      _ = (∑ i : Fin n, (d i) ^ 2)
            + (-(2 * η)) * (∑ i : Fin n, grad i * d i)
            + η ^ 2 * (∑ i : Fin n, (grad i) ^ 2) := by
              rw [Finset.sum_add_distrib, Finset.sum_add_distrib,
                Finset.mul_sum, Finset.mul_sum]
      _ = (∑ i : Fin n, (d i) ^ 2)
            - 2 * η * (∑ i : Fin n, grad i * d i)
            + η ^ 2 * (∑ i : Fin n, (grad i) ^ 2) := by
              ring
  rw [hshape, hexp]
  have hinner_lower : μ * vecNorm2 d ^ 2 ≤ ∑ i : Fin n, grad i * d i := by
    simpa [d] using hstrong
  have hgrad_upper : η ^ 2 * vecNorm2 grad ^ 2 ≤
      η * (∑ i : Fin n, grad i * d i) := by
    have h := mul_le_mul_of_nonneg_left hsmooth hη0
    nlinarith
  nlinarith [hinner_lower, hgrad_upper]

/-- One step of mini-batch SGD in expectation. The stochastic gradient is
`grad + noise`. Suppose `E⟨x - η grad - x⋆, noise⟩ = 0` (`hcross`, a
consequence of unbiasedness) and `E‖noise‖₂² ≤ varianceBudget` (`hvar`). Under
the two inequalities of `gradient_step_contract_of_strong_smooth`,

  `E‖x - η (grad + noise) - x⋆‖₂² ≤ (1 - μ η) ‖x - x⋆‖₂² + η² varianceBudget`.

With `varianceBudget = σ_F² / b` (Assumption 5.5) this is the one-step
contraction of Appendix A.4 with its nonpositive term dropped. -/
theorem expected_sgd_step_contraction_from_moments {Ω : Type} {n : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (η μ varianceBudget : ℝ)
    (x xstar grad : Fin n → ℝ) (noise : Ω → Fin n → ℝ)
    (hη0 : 0 ≤ η)
    (hstrong : μ * vecNorm2 (fun i => x i - xstar i) ^ 2 ≤
      ∑ i : Fin n, grad i * (x i - xstar i))
    (hsmooth : η * vecNorm2 grad ^ 2 ≤
      ∑ i : Fin n, grad i * (x i - xstar i))
    (hcross : E (fun ω =>
        ∑ i : Fin n, (x i - η * grad i - xstar i) * noise ω i) = 0)
    (hvar : E (fun ω => vecNorm2 (noise ω) ^ 2) ≤ varianceBudget) :
    E (fun ω =>
        vecNorm2 (fun i => x i - η * (grad i + noise ω i) - xstar i) ^ 2) ≤
      (1 - μ * η) * vecNorm2 (fun i => x i - xstar i) ^ 2
        + η ^ 2 * varianceBudget := by
  let y : Fin n → ℝ := fun i => x i - η * grad i - xstar i
  let N : Ω → ℝ := fun ω => vecNorm2 (noise ω) ^ 2
  let C : Ω → ℝ := fun ω => ∑ i : Fin n, y i * noise ω i
  have hstep_shape : ∀ ω,
      (fun i : Fin n => x i - η * (grad i + noise ω i) - xstar i) =
        fun i => y i - η * noise ω i := by
    intro ω
    funext i
    dsimp [y]
    ring
  have hpoint : ∀ ω,
      vecNorm2 (fun i => x i - η * (grad i + noise ω i) - xstar i) ^ 2 =
        vecNorm2 y ^ 2 - 2 * η * C ω + η ^ 2 * N ω := by
    intro ω
    rw [hstep_shape ω, vecNorm2_sq, vecNorm2_sq]
    dsimp [vecNorm2Sq, C, N]
    rw [vecNorm2_sq]
    dsimp [vecNorm2Sq]
    calc
      ∑ i : Fin n, (y i - η * noise ω i) ^ 2
          = ∑ i : Fin n,
              ((y i) ^ 2 + (-(2 * η)) * (y i * noise ω i)
                + η ^ 2 * (noise ω i) ^ 2) := by
              apply Finset.sum_congr rfl
              intro i _
              ring
      _ = (∑ i : Fin n, (y i) ^ 2)
            + (-(2 * η)) * (∑ i : Fin n, y i * noise ω i)
            + η ^ 2 * (∑ i : Fin n, (noise ω i) ^ 2) := by
              rw [Finset.sum_add_distrib, Finset.sum_add_distrib,
                Finset.mul_sum, Finset.mul_sum]
      _ = (∑ i : Fin n, (y i) ^ 2)
            - 2 * η * (∑ i : Fin n, y i * noise ω i)
            + η ^ 2 * (∑ i : Fin n, (noise ω i) ^ 2) := by
              ring
  have hEeq :
      E (fun ω =>
          vecNorm2 (fun i => x i - η * (grad i + noise ω i) - xstar i) ^ 2)
        = vecNorm2 y ^ 2 - 2 * η * E C + η ^ 2 * E N := by
    calc
      E (fun ω =>
          vecNorm2 (fun i => x i - η * (grad i + noise ω i) - xstar i) ^ 2)
          = E (fun ω => vecNorm2 y ^ 2 + ((-2 * η) * C ω + η ^ 2 * N ω)) := by
              apply congrArg E
              funext ω
              rw [hpoint ω]
              ring
      _ = E (fun _ : Ω => vecNorm2 y ^ 2) +
            E (fun ω => (-2 * η) * C ω + η ^ 2 * N ω) := hE.add _ _
      _ = vecNorm2 y ^ 2 +
            (E (fun ω => (-2 * η) * C ω) + E (fun ω => η ^ 2 * N ω)) := by
              rw [hE.const, hE.add]
      _ = vecNorm2 y ^ 2 - 2 * η * E C + η ^ 2 * E N := by
              rw [hE.const_mul, hE.const_mul]
              ring
  have hdet := gradient_step_contract_of_strong_smooth η μ x xstar grad
    hη0 hstrong hsmooth
  have hcross' : E C = 0 := by
    simpa [C, y] using hcross
  rw [hEeq, hcross']
  have hvar_scaled : η ^ 2 * E N ≤ η ^ 2 * varianceBudget :=
    mul_le_mul_of_nonneg_left hvar (sq_nonneg η)
  nlinarith [hdet, hvar_scaled]

/-- Closed form of `ν_s` (Theorem 5.8): the one-step term `η² σ_F² / b`
accumulated over `s` steps with factor `1 - μ η` equals
`η σ_F² (1 - (1 - μ η)^s) / (μ b)`. -/
theorem paper_nu_s_eq_geometric_variance (μ η σ_g2 batch : ℝ) (s : ℕ)
    (hμ : μ ≠ 0) (hη : η ≠ 0) (hbatch : batch ≠ 0) :
    (∑ k ∈ Finset.range s, (1 - μ * η) ^ k) * (η ^ 2 * σ_g2 / batch)
      =
    η * σ_g2 * (1 - (1 - μ * η) ^ s) / (μ * batch) := by
  have hμη : μ * η ≠ 0 := mul_ne_zero hμ hη
  have hq : 1 - μ * η ≠ 1 := by
    intro h
    apply hμη
    linarith
  rw [geom_sum_eq hq]
  field_simp [hμ, hη, hbatch, hμη]
  ring

/-- Abstract conditional expectation with respect to a filtration: `CE k X`
stands for `E[X | F_k]`. The interface consists of the tower property
`E (CE k X) = E X`, monotonicity, additivity, homogeneity, and the value on
constants. Appendix A.4 conditions on the sample history of the preceding
blocks; here the levels are indexed by inner steps.

As for `IsExpectation`, the properties are required for all functions `Ω → ℝ`,
and `FiniteProbability` constructs an instance. -/
structure IsConditionalExpectation {Ω : Type} (E : (Ω → ℝ) → ℝ)
    (CE : ℕ → (Ω → ℝ) → Ω → ℝ) : Prop where
  tower : ∀ k X, E (CE k X) = E X
  mono : ∀ k {X Y}, (∀ ω, X ω ≤ Y ω) → ∀ ω, CE k X ω ≤ CE k Y ω
  add : ∀ k X Y, CE k (fun ω => X ω + Y ω) = fun ω => CE k X ω + CE k Y ω
  const_mul : ∀ k (c : ℝ) X, CE k (fun ω => c * X ω) = fun ω => c * CE k X ω
  const : ∀ k (c : ℝ), CE k (fun _ : Ω => c) = fun _ => c

/-- For a fixed level `k` and outcome `ω0`, the functional `X ↦ CE k X ω0`
satisfies `IsExpectation`. Bounds proved for an expectation therefore hold
under conditioning. -/
theorem conditionalExpectationPointIsExpectation {Ω : Type} {E : (Ω → ℝ) → ℝ}
    {CE : ℕ → (Ω → ℝ) → Ω → ℝ} (hCE : IsConditionalExpectation E CE)
    (k : ℕ) (ω0 : Ω) :
    IsExpectation (fun X => CE k X ω0) where
  mono := by
    intro X Y hXY
    exact hCE.mono k hXY ω0
  add := by
    intro X Y
    exact congrFun (hCE.add k X Y) ω0
  const_mul := by
    intro c X
    exact congrFun (hCE.const_mul k c X) ω0
  const := by
    intro c
    exact congrFun (hCE.const k c) ω0

/-- If each component of the noise has conditional expectation zero, then
`CE k ⟨c, noise⟩ ω0 = 0` for every fixed vector `c`. -/
theorem conditional_cross_term_zero_of_unbiased {Ω : Type} {n : ℕ}
    {E : (Ω → ℝ) → ℝ} (CE : ℕ → (Ω → ℝ) → Ω → ℝ)
    (hCE : IsConditionalExpectation E CE) (k : ℕ)
    (c : Fin n → ℝ) (noise : Ω → Fin n → ℝ) (ω0 : Ω)
    (hunbiased : ∀ i, CE k (fun ω => noise ω i) ω0 = 0) :
    CE k (fun ω => ∑ i : Fin n, c i * noise ω i) ω0 = 0 := by
  have hsum : ∀ s : Finset (Fin n),
      CE k (fun ω => ∑ i ∈ s, c i * noise ω i) ω0 =
        ∑ i ∈ s, CE k (fun ω => c i * noise ω i) ω0 := by
    intro s
    induction s using Finset.induction_on with
    | empty =>
        simpa using congrFun (hCE.const k (0 : ℝ)) ω0
    | insert a s ha ih =>
        rw [Finset.sum_insert ha]
        calc
          CE k (fun ω => ∑ i ∈ insert a s, c i * noise ω i) ω0
              = CE k (fun ω => c a * noise ω a + ∑ i ∈ s, c i * noise ω i) ω0 := by
                    congr 1
                    funext ω
                    rw [Finset.sum_insert ha]
          _ = CE k (fun ω => c a * noise ω a) ω0
                  + CE k (fun ω => ∑ i ∈ s, c i * noise ω i) ω0 := by
                    exact congrFun (hCE.add k _ _) ω0
          _ = CE k (fun ω => c a * noise ω a) ω0
                  + ∑ i ∈ s, CE k (fun ω => c i * noise ω i) ω0 := by
                    rw [ih]
  rw [hsum Finset.univ]
  calc
    (∑ i : Fin n, CE k (fun ω => c i * noise ω i) ω0)
        = ∑ i : Fin n, c i * CE k (fun ω => noise ω i) ω0 := by
            apply Finset.sum_congr rfl
            intro i _
            exact congrFun (hCE.const_mul k (c i) (fun ω => noise ω i)) ω0
    _ = 0 := by
            simp [hunbiased]

/-- A conditional one-step contraction
`CE k ‖X⁺ - x⋆‖₂² ≤ a₁ ‖X - x⋆‖₂² + c₁` that holds for every outcome gives, by
the tower property, `E‖X⁺ - x⋆‖₂² ≤ a₁ E‖X - x⋆‖₂² + c₁`. -/
theorem expected_step_contraction_of_conditional_vec {Ω : Type} {n : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (CE : ℕ → (Ω → ℝ) → Ω → ℝ) (hCE : IsConditionalExpectation E CE)
    (k : ℕ) (X Xnext : Ω → Fin n → ℝ) (xstar : Fin n → ℝ) (a1 c1 : ℝ)
    (hcond : ∀ ω,
      CE k (fun ω => vecNorm2 (fun i => Xnext ω i - xstar i) ^ 2) ω ≤
        a1 * vecNorm2 (fun i => X ω i - xstar i) ^ 2 + c1) :
    expectedVecSqDist E Xnext xstar ≤
      a1 * expectedVecSqDist E X xstar + c1 := by
  let nextSq : Ω → ℝ := fun ω => vecNorm2 (fun i => Xnext ω i - xstar i) ^ 2
  let currSq : Ω → ℝ := fun ω => vecNorm2 (fun i => X ω i - xstar i) ^ 2
  calc
    expectedVecSqDist E Xnext xstar = E nextSq := rfl
    _ = E (CE k nextSq) := (hCE.tower k nextSq).symm
    _ ≤ E (fun ω => a1 * currSq ω + c1) := by
          exact hE.mono (by simpa [nextSq, currSq] using hcond)
    _ = E (fun ω => a1 * currSq ω) + E (fun _ : Ω => c1) := hE.add _ _
    _ = a1 * E currSq + c1 := by rw [hE.const_mul, hE.const]
    _ = a1 * expectedVecSqDist E X xstar + c1 := rfl

/-- Random iterate after `t` inner steps. `step t` maps the random iterate
before inner step `t` to the one after it; all iterates are random variables on
the same sample space. -/
def stochasticBlockState {Ω : Type} {n : ℕ}
    (step : ℕ → (Ω → Fin n → ℝ) → Ω → Fin n → ℝ) :
    ℕ → (Ω → Fin n → ℝ) → Ω → Fin n → ℝ
  | 0, X => X
  | t + 1, X => step t (stochasticBlockState step t X)

/-- Expected loss gap `E[F(x̂_h) - F(x⋆)]`. -/
noncomputable def expectedLossGap {Ω : Type} {n : ℕ} (E : (Ω → ℝ) → ℝ)
    (F : (Fin n → ℝ) → ℝ) (xhat : ℕ → Ω → Fin n → ℝ)
    (xstar : Fin n → ℝ) (h : ℕ) : ℝ :=
  E (fun ω => F (xhat h ω) - F xstar)

/-- A bound `‖e(ω)‖₂ ≤ B` for every outcome `ω` gives `E‖e‖₂² ≤ B²`.
Theorem 5.8 assumes `‖e_h‖₂ ≤ ρ` almost surely; here the bound is required for
all `ω`. -/
theorem expected_sq_error_le_of_pathwise_bound {Ω : Type} {n : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (e : Ω → Fin n → ℝ) (B : ℝ) (hB0 : 0 ≤ B)
    (hB : ∀ ω, vecNorm2 (e ω) ≤ B) :
    E (fun ω => vecNorm2 (e ω) ^ 2) ≤ B ^ 2 := by
  have hpoint : ∀ ω, vecNorm2 (e ω) ^ 2 ≤ B ^ 2 := by
    intro ω
    nlinarith [hB ω, vecNorm2_nonneg (e ω), hB0]
  calc
    E (fun ω => vecNorm2 (e ω) ^ 2)
        ≤ E (fun _ : Ω => B ^ 2) := hE.mono hpoint
    _ = B ^ 2 := hE.const (B ^ 2)

/-- The expected-distance bound Eq. (15) from a block contraction and a
second-moment bound on the perturbation. The recursion, the block contraction,
and the perturbation bound are assumed for the blocks `h < M`. -/
theorem casgd_global_convergence_expected_vec_finite_horizon {Ω : Type} {n : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (xhat : ℕ → Ω → Fin n → ℝ) (xstar : Fin n → ℝ)
    (Phi e : ℕ → Ω → Fin n → ℝ)
    (a νs ρ χ : ℝ) (hχ : 0 < χ) (ha : 0 ≤ a)
    (hq1 : (1 + χ) * a < 1) (M : ℕ)
    (hstep : ∀ h, h < M → ∀ ω, xhat (h + 1) ω = fun i => Phi h ω i + e h ω i)
    (hcontract : ∀ h, h < M →
        E (fun ω => vecNorm2 (fun i => Phi h ω i - xstar i) ^ 2) ≤
          a * expectedSqDist E xhat xstar h + νs)
    (herr : ∀ h, h < M → E (fun ω => vecNorm2 (e h ω) ^ 2) ≤ ρ ^ 2) :
    expectedSqDist E xhat xstar M ≤
      ((1 + χ) * a) ^ M * expectedSqDist E xhat xstar 0
        + (1 - ((1 + χ) * a) ^ M) / (1 - (1 + χ) * a)
            * ((1 + χ) * νs + (1 + χ⁻¹) * ρ ^ 2) := by
  have h1χ : (0 : ℝ) ≤ 1 + χ := by linarith
  have h1χi : (0 : ℝ) ≤ 1 + χ⁻¹ := by have := inv_pos.mpr hχ; linarith
  have hq0 : (0 : ℝ) ≤ (1 + χ) * a := mul_nonneg h1χ ha
  have hrec : ∀ h, h < M →
      expectedSqDist E xhat xstar (h + 1) ≤
        (1 + χ) * a * expectedSqDist E xhat xstar h
          + ((1 + χ) * νs + (1 + χ⁻¹) * ρ ^ 2) := by
    intro h hh
    let X : Ω → ℝ := fun ω => vecNorm2 (fun i => Phi h ω i - xstar i) ^ 2
    let Y : Ω → ℝ := fun ω => vecNorm2 (e h ω) ^ 2
    have hpoint :
        ∀ ω,
          vecNorm2 (fun i => xhat (h + 1) ω i - xstar i) ^ 2
            ≤ (1 + χ) * X ω + (1 + χ⁻¹) * Y ω := by
      intro ω
      have hxe : (fun i => xhat (h + 1) ω i - xstar i)
          = fun i => (Phi h ω i - xstar i) + e h ω i := by
        funext i
        rw [hstep h hh ω]
        ring
      calc
        vecNorm2 (fun i => xhat (h + 1) ω i - xstar i) ^ 2
            = vecNorm2 (fun i => (Phi h ω i - xstar i) + e h ω i) ^ 2 := by rw [hxe]
        _ ≤ (1 + χ) * vecNorm2 (fun i => Phi h ω i - xstar i) ^ 2
              + (1 + χ⁻¹) * vecNorm2 (e h ω) ^ 2 :=
            young_sq_vec (fun i => Phi h ω i - xstar i) (e h ω) χ hχ
        _ = (1 + χ) * X ω + (1 + χ⁻¹) * Y ω := by simp [X, Y]
    have hmono :
        expectedSqDist E xhat xstar (h + 1) ≤
          E (fun ω => (1 + χ) * X ω + (1 + χ⁻¹) * Y ω) :=
      hE.mono hpoint
    calc
      expectedSqDist E xhat xstar (h + 1)
          ≤ E (fun ω => (1 + χ) * X ω + (1 + χ⁻¹) * Y ω) := hmono
      _ = E (fun ω => (1 + χ) * X ω) + E (fun ω => (1 + χ⁻¹) * Y ω) :=
            hE.add _ _
      _ = (1 + χ) * E X + (1 + χ⁻¹) * E Y := by
            rw [hE.const_mul, hE.const_mul]
      _ ≤ (1 + χ) * (a * expectedSqDist E xhat xstar h + νs)
            + (1 + χ⁻¹) * ρ ^ 2 := by
            have hc : E X ≤ a * expectedSqDist E xhat xstar h + νs := by
              simpa [X] using hcontract h hh
            have he : E Y ≤ ρ ^ 2 := by
              simpa [Y] using herr h hh
            exact add_le_add (mul_le_mul_of_nonneg_left hc h1χ)
              (mul_le_mul_of_nonneg_left he h1χi)
      _ = (1 + χ) * a * expectedSqDist E xhat xstar h
            + ((1 + χ) * νs + (1 + χ⁻¹) * ρ ^ 2) := by ring
  exact global_convergence_upto (fun h => expectedSqDist E xhat xstar h)
    ((1 + χ) * a) ((1 + χ) * νs + (1 + χ⁻¹) * ρ ^ 2) hq0 hq1 M hrec

/-- Final-loss bound of Theorem 5.8. If
`F(x) - F(x⋆) ≤ (L_F/2) ‖x - x⋆‖₂²` holds for every outcome (`hpoint`) and
`E‖x - x⋆‖₂² ≤ B`, then `E[F(x) - F(x⋆)] ≤ (L_F/2) B`. Appendix A.4 obtains the
pointwise inequality from `L_F`-smoothness and `∇F(x⋆) = 0`; here it is a
hypothesis, and `loss_gap_le_of_smooth` (`OptimizationModel`) derives it. -/
theorem expected_loss_gap_le_of_sqdist {Ω : Type} {n : ℕ}
    (E : (Ω → ℝ) → ℝ) (hE : IsExpectation E)
    (F : (Fin n → ℝ) → ℝ) (x : Ω → Fin n → ℝ) (xstar : Fin n → ℝ)
    (LF B : ℝ) (hLF0 : 0 ≤ LF)
    (hpoint : ∀ ω, F (x ω) - F xstar ≤
        (LF / 2) * vecNorm2 (fun i => x ω i - xstar i) ^ 2)
    (hB : E (fun ω => vecNorm2 (fun i => x ω i - xstar i) ^ 2) ≤ B) :
    E (fun ω => F (x ω) - F xstar) ≤ (LF / 2) * B := by
  have hcoef : 0 ≤ LF / 2 := by nlinarith
  calc
    E (fun ω => F (x ω) - F xstar)
        ≤ E (fun ω => (LF / 2) * vecNorm2 (fun i => x ω i - xstar i) ^ 2) :=
          hE.mono hpoint
    _ = (LF / 2) * E (fun ω => vecNorm2 (fun i => x ω i - xstar i) ^ 2) :=
          hE.const_mul _ _
    _ ≤ (LF / 2) * B := mul_le_mul_of_nonneg_left hB hcoef

end SStep.CASGD
