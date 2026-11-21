-- SStep/CASGD/BlockStructure.lean

import SStep.CASGD.CombinedSourceBounds

/-!
# Strict block lower triangular part

The inner recurrence of one CA-SGD outer iteration involves `G_L`, the strict
block lower triangular part of the Gram matrix `G = YYᵀ` with respect to the
partition of the `sb` sampled rows into `s` blocks of size `b` (Section 5.3).
This file defines that part for a square matrix and proves the majorant bounds
used with it.

Index `i : Fin N` lies in block `i / b`. The strict block lower triangular part
keeps entry `(i, j)` when the block of `j` precedes the block of `i`, that is,
when `j / b < i / b`.

## Main results

* `strictBlockLower`: the definition.
* `strictBlockLower_abs_le_mask`: an entrywise majorant passes to the strict
  block lower triangular part.
* `applyVec_vecNorm2_le_of_entry_le`: `|E| ≤ B` entrywise implies
  `‖E d‖₂ ≤ ‖B |d|‖₂`.
* `strictBlockLower_apply_bound_scaled`: the step
  `‖Δ_G d‖₂ ≤ θ_G ‖H_L |d|‖₂ = θ_G T_G` in the proof of Lemma A.1(ii), with
  `T_G` from Eq. (7).

Nilpotency and the finite Neumann sum for this structure are in
`Nilpotent.lean`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-- Strict block lower triangular part of a square matrix for blocks of size
`b`: entry `(i, j)` is kept if `j / b < i / b` and is zero otherwise. For
`M = YYᵀ` this is `G_L` of Section 5.3, and for `M = |Y| |Y|ᵀ` it is `H_L`. -/
def strictBlockLower (b : ℕ) {N : ℕ} (M : Fin N → Fin N → ℝ) :
    Fin N → Fin N → ℝ :=
  fun i j => if (j : ℕ) / b < (i : ℕ) / b then M i j else 0

/-- An entrywise majorant passes to the strict block lower triangular part: if
`|M_ij| ≤ B_ij`, then `|(M_L)_ij| ≤ (B_L)_ij`. With `M = YYᵀ` and
`B = |Y| |Y|ᵀ` this is the step from `|YYᵀ| ≤ |Y| |Y|ᵀ` to `|G_L| ≤ H_L`
(Appendix A.1). -/
theorem strictBlockLower_abs_le_mask (b : ℕ) {N : ℕ}
    (M B : Fin N → Fin N → ℝ) (i j : Fin N) (hMB : |M i j| ≤ B i j) :
    |strictBlockLower b M i j| ≤ strictBlockLower b B i j := by
  by_cases h : (j : ℕ) / b < (i : ℕ) / b
  · simpa [strictBlockLower, h] using hMB
  · simp [strictBlockLower, h]

/-- **Entrywise majorant and the 2-norm of a matrix-vector product.**

If `|E_ij| ≤ B_ij` for all `i, j`, then

  `‖E d‖₂ ≤ ‖B |d|‖₂`.

This is the argument behind `‖|G_L| |d|‖₂ ≤ ‖H_L |d|‖₂ = T_G` and
`‖Yᵀ d‖₂ ≤ ‖|Y|ᵀ |d|‖₂ = T_g` in Appendix A.1. -/
theorem applyVec_vecNorm2_le_of_entry_le {m p : ℕ}
    (E B : Fin m → Fin p → ℝ) (d : Fin p → ℝ)
    (hE : ∀ i j, |E i j| ≤ B i j) :
    vecNorm2 (fun i : Fin m => ∑ j : Fin p, E i j * d j) ≤
      vecNorm2 (fun i : Fin m => ∑ j : Fin p, B i j * |d j|) := by
  apply vecNorm2_le_of_abs_le
  intro i
  calc
    |∑ j : Fin p, E i j * d j|
        ≤ ∑ j : Fin p, |E i j * d j| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j : Fin p, |E i j| * |d j| := by
          apply Finset.sum_congr rfl; intro j _; rw [abs_mul]
    _ ≤ ∑ j : Fin p, B i j * |d j| := by
          apply Finset.sum_le_sum; intro j _
          exact mul_le_mul_of_nonneg_right (hE i j) (abs_nonneg _)

/-- The strict block lower triangular part commutes with multiplication by a
scalar. -/
theorem strictBlockLower_const_mul (b : ℕ) {N : ℕ} (c : ℝ)
    (M : Fin N → Fin N → ℝ) (i j : Fin N) :
    strictBlockLower b (fun a c' => c * M a c') i j
      = c * strictBlockLower b M i j := by
  by_cases h : (j : ℕ) / b < (i : ℕ) / b <;> simp [strictBlockLower, h]

/-- **Scaled majorant for the strict block lower triangular part.**

If `|E_ij| ≤ scale * H_ij` for all `i, j` with `scale ≥ 0`, then

  `‖E_L d‖₂ ≤ scale * ‖H_L |d|‖₂`,

where the subscript `L` denotes the strict block lower triangular part. With
`E = Ĝ - G`, `H = |Y| |Y|ᵀ`, and `scale = θ_G` this is `‖Δ_G d‖₂ ≤ θ_G T_G` in
the proof of Lemma A.1(ii); multiplication by `α` gives `‖q_G‖₂ ≤ B_G`. -/
theorem strictBlockLower_apply_bound_scaled {N : ℕ} (b : ℕ)
    (scale : ℝ) (hscale : 0 ≤ scale)
    (E H : Fin N → Fin N → ℝ) (d : Fin N → ℝ)
    (hE : ∀ i j, |E i j| ≤ scale * H i j) :
    vecNorm2 (fun i : Fin N => ∑ j : Fin N, strictBlockLower b E i j * d j) ≤
      scale * vecNorm2 (fun i : Fin N => ∑ j : Fin N, strictBlockLower b H i j * |d j|) := by
  have hmask : ∀ i j, |strictBlockLower b E i j| ≤
      strictBlockLower b (fun a c => scale * H a c) i j :=
    fun i j => strictBlockLower_abs_le_mask b E (fun a c => scale * H a c) i j (hE i j)
  have hbase := applyVec_vecNorm2_le_of_entry_le (strictBlockLower b E)
    (strictBlockLower b (fun a c => scale * H a c)) d hmask
  have hcomm :
      (fun i : Fin N => ∑ j : Fin N,
          strictBlockLower b (fun a c => scale * H a c) i j * |d j|)
        =
      (fun i : Fin N => scale * ∑ j : Fin N, strictBlockLower b H i j * |d j|) := by
    funext i
    simp only [strictBlockLower_const_mul]
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  calc
    vecNorm2 (fun i : Fin N => ∑ j : Fin N, strictBlockLower b E i j * d j)
        ≤ vecNorm2 (fun i : Fin N => ∑ j : Fin N,
            strictBlockLower b (fun a c => scale * H a c) i j * |d j|) := hbase
    _ = scale * vecNorm2 (fun i : Fin N =>
            ∑ j : Fin N, strictBlockLower b H i j * |d j|) := by
          rw [hcomm, vecNorm2_smul, abs_of_nonneg hscale]

end SStep.CASGD
