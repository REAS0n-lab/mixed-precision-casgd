-- SStep/CASGD/GlobalConvergence.lean

import Mathlib.Algebra.Field.GeomSum
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# Perturbed geometric recursion

Scalar part of the proof of Theorem 5.8 (Appendix A.4). With
`r_h = E‖x̂_h - x⋆‖₂²`, that proof establishes the one-block inequality
`r_{h+1} ≤ q r_h + C` with `q = ω = (1 + χ) a` and
`C = (1 + χ) ν_s + (1 + χ⁻¹) ρ²`, and unrolls it over `M` blocks. This file
proves the unrolling for an arbitrary real sequence. The one-block inequality
is a hypothesis here; `Assembly.lean` derives it from a block contraction and a
bound on the perturbation.

## Main definitions and results

* `IsExpectation`: the abstract expectation interface of the stochastic
  statements.
* `geom_sum_step`: `∑_{k<m+1} qᵏ = q ∑_{k<m} qᵏ + 1`.
* `perturbed_geom_recursion`: `r_{h+1} ≤ q r_h + C` implies
  `r_M ≤ q^M r_0 + (∑_{k<M} qᵏ) C`.
* `global_convergence`: for `0 ≤ q < 1`,
  `r_M ≤ q^M r_0 + (1 - q^M)/(1 - q) C`. With `q = ω` this is the form of
  Eq. (15), since `C/(1 - ω) = R_χ²`.
* `perturbed_geom_recursion_upto`, `global_convergence_upto`: the same with the
  recursion assumed only for `h < M`.
-/

open scoped BigOperators

namespace SStep.CASGD

/-- Abstract expectation operator on real random variables over a sample space
`Ω`. The convergence proof uses only monotonicity, additivity, homogeneity, and
`E c = c` for constants, so these four properties form the interface.

The properties are required for all functions `Ω → ℝ`. The expectation over a
finite sample space satisfies them; `FiniteProbability` constructs that
instance. -/
structure IsExpectation {Ω : Type} (E : (Ω → ℝ) → ℝ) : Prop where
  mono : ∀ {X Y : Ω → ℝ}, (∀ ω, X ω ≤ Y ω) → E X ≤ E Y
  add : ∀ X Y : Ω → ℝ, E (fun ω => X ω + Y ω) = E X + E Y
  const_mul : ∀ (c : ℝ) (X : Ω → ℝ), E (fun ω => c * X ω) = c * E X
  const : ∀ c : ℝ, E (fun _ : Ω => c) = c

/-- `∑_{k<m+1} qᵏ = q ∑_{k<m} qᵏ + 1`. -/
theorem geom_sum_step (q : ℝ) (m : ℕ) :
    (∑ k ∈ Finset.range (m + 1), q ^ k) = q * (∑ k ∈ Finset.range m, q ^ k) + 1 := by
  rw [Finset.sum_range_succ', pow_zero, Finset.mul_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro k _
  rw [pow_succ]
  ring

/-- **Perturbed geometric recursion.** If `r_{h+1} ≤ q r_h + C` for all `h`
with `q ≥ 0`, then `r_M ≤ q^M r_0 + (∑_{k<M} qᵏ) C`. -/
theorem perturbed_geom_recursion (r : ℕ → ℝ) (q C : ℝ) (hq : 0 ≤ q)
    (hrec : ∀ h, r (h + 1) ≤ q * r h + C) :
    ∀ M, r M ≤ q ^ M * r 0 + (∑ k ∈ Finset.range M, q ^ k) * C := by
  intro M
  induction M with
  | zero => simp
  | succ M ih =>
      calc
        r (M + 1) ≤ q * r M + C := hrec M
        _ ≤ q * (q ^ M * r 0 + (∑ k ∈ Finset.range M, q ^ k) * C) + C :=
              add_le_add (mul_le_mul_of_nonneg_left ih hq) le_rfl
        _ = q ^ (M + 1) * r 0 + (∑ k ∈ Finset.range (M + 1), q ^ k) * C := by
              rw [geom_sum_step]; ring

/-- Perturbed geometric recursion over a finite horizon: the inequality
`r_{h+1} ≤ q r_h + C` is assumed only for `h < M`. -/
theorem perturbed_geom_recursion_upto (r : ℕ → ℝ) (q C : ℝ) (hq : 0 ≤ q) :
    ∀ M, (∀ h, h < M → r (h + 1) ≤ q * r h + C) →
      r M ≤ q ^ M * r 0 + (∑ k ∈ Finset.range M, q ^ k) * C := by
  intro M
  induction M with
  | zero =>
      intro _
      simp
  | succ M ih =>
      intro hrec
      have ihM : r M ≤ q ^ M * r 0 + (∑ k ∈ Finset.range M, q ^ k) * C :=
        ih (fun h hh => hrec h (Nat.lt_trans hh (Nat.lt_succ_self M)))
      calc
        r (M + 1) ≤ q * r M + C := hrec M (Nat.lt_succ_self M)
        _ ≤ q * (q ^ M * r 0 + (∑ k ∈ Finset.range M, q ^ k) * C) + C :=
              add_le_add (mul_le_mul_of_nonneg_left ihM hq) le_rfl
        _ = q ^ (M + 1) * r 0 + (∑ k ∈ Finset.range (M + 1), q ^ k) * C := by
              rw [geom_sum_step]; ring

/-- **Closed form of the perturbed recursion** (scalar form of Eq. (15)).
If `r_{h+1} ≤ q r_h + C` for all `h` and `0 ≤ q < 1`, then

  `r_M ≤ q^M r_0 + (1 - q^M)/(1 - q) C`. -/
theorem global_convergence (r : ℕ → ℝ) (q C : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hrec : ∀ h, r (h + 1) ≤ q * r h + C) (M : ℕ) :
    r M ≤ q ^ M * r 0 + (1 - q ^ M) / (1 - q) * C := by
  have hbase := perturbed_geom_recursion r q C hq0 hrec M
  have hgeom : (∑ k ∈ Finset.range M, q ^ k) = (1 - q ^ M) / (1 - q) := by
    have h1 : q ≠ 1 := ne_of_lt hq1
    have h2 : q - 1 ≠ 0 := by intro h; apply h1; linarith
    have h3 : (1 : ℝ) - q ≠ 0 := by intro h; apply h1; linarith
    rw [geom_sum_eq h1]
    field_simp
    ring
  rwa [hgeom] at hbase

/-- Closed form of the perturbed recursion over a finite horizon: the
inequality `r_{h+1} ≤ q r_h + C` is assumed only for `h < M`. -/
theorem global_convergence_upto (r : ℕ → ℝ) (q C : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1)
    (M : ℕ) (hrec : ∀ h, h < M → r (h + 1) ≤ q * r h + C) :
    r M ≤ q ^ M * r 0 + (1 - q ^ M) / (1 - q) * C := by
  have hbase := perturbed_geom_recursion_upto r q C hq0 M hrec
  have hgeom : (∑ k ∈ Finset.range M, q ^ k) = (1 - q ^ M) / (1 - q) := by
    have h1 : q ≠ 1 := ne_of_lt hq1
    have h2 : q - 1 ≠ 0 := by intro h; apply h1; linarith
    have h3 : (1 : ℝ) - q ≠ 0 := by intro h; apply h1; linarith
    rw [geom_sum_eq h1]
    field_simp
    ring
  rwa [hgeom] at hbase

end SStep.CASGD
