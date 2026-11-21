-- SStep/CASGD/Preliminaries.lean

import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import LeanFpAnalysis.FP.Analysis.Rounding
import LeanFpAnalysis.FP.Analysis.MatrixAlgebra

/-!
# Preliminaries of the local error analysis

* Elementary 2-norm bounds, the product of two stored scalars, and
  `‖Y‖₂ ≤ √(sb)` under Assumption 5.1.
* `strictBlockLower`: the strict block lower triangular part of a matrix with
  respect to blocks of size `b` (Section 5.3). Entry `(i, j)` is kept when
  `j / b < i / b`.
* `matPow_strictBlockLower_eq_zero`: its `s`-th power vanishes on
  `Fin (s * b)`, so the inverse in the definition of `K_s` (Eq. (6)) is a
  finite Neumann sum.
* `master_decomposition_rect`: the 2-norm of the error decomposition Eq. (22).
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## Vector bounds -/

/-- Triangle inequality in the 2-norm for a sum of three vectors, with the
summands as explicit arguments. -/
theorem vecNorm2_add3_le {m : ℕ} (a b c : Fin m → ℝ) :
    vecNorm2 (fun i => a i + b i + c i) ≤
      vecNorm2 a + vecNorm2 b + vecNorm2 c := by
  refine le_trans (vecNorm2_add_le (fun i => a i + b i) c) ?_
  exact add_le_add (vecNorm2_add_le a b) le_rfl

/-- A componentwise bound `|e_i| ≤ c S_i` with `c ≥ 0` gives
`‖e‖₂ ≤ c ‖S‖₂`. It carries a componentwise AllReduce bound of the form of
Eq. (5) to the 2-norm. -/
theorem scaled_error_vecNorm2 {m : ℕ} (c : ℝ) (hc : 0 ≤ c)
    (e S : Fin m → ℝ) (he : ∀ i, |e i| ≤ c * S i) :
    vecNorm2 e ≤ c * vecNorm2 S := by
  calc
    vecNorm2 e ≤ vecNorm2 (fun i => c * S i) :=
      vecNorm2_le_of_abs_le e (fun i => c * S i) he
    _ = |c| * vecNorm2 S := vecNorm2_smul c S
    _ = c * vecNorm2 S := by rw [abs_of_nonneg hc]

/-- **Product of two stored scalars.** If `|a' - a| ≤ u |a|` and
`|b' - b| ≤ u |b|`, then `|a'b' - ab| ≤ u(2 + u) |a| |b|`, where
`u(2 + u) = (1 + u)² - 1`. -/
theorem mul_storage_error (u a b a' b' : ℝ) (hu : 0 ≤ u)
    (ha : |a' - a| ≤ u * |a|) (hb : |b' - b| ≤ u * |b|) :
    |a' * b' - a * b| ≤ u * (2 + u) * (|a| * |b|) := by
  have hexp : a' * b' - a * b
      = (a' - a) * b + a * (b' - b) + (a' - a) * (b' - b) := by ring
  have h1 : |(a' - a) * b| ≤ (u * |a|) * |b| := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_right ha (abs_nonneg _)
  have h2 : |a * (b' - b)| ≤ |a| * (u * |b|) := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hb (abs_nonneg _)
  have h3 : |(a' - a) * (b' - b)| ≤ (u * |a|) * (u * |b|) := by
    rw [abs_mul]
    exact mul_le_mul ha hb (abs_nonneg _) (mul_nonneg hu (abs_nonneg _))
  rw [hexp]
  calc
    |(a' - a) * b + a * (b' - b) + (a' - a) * (b' - b)|
        ≤ |(a' - a) * b + a * (b' - b)| + |(a' - a) * (b' - b)| := abs_add_le _ _
    _ ≤ (|(a' - a) * b| + |a * (b' - b)|) + |(a' - a) * (b' - b)| :=
          add_le_add (abs_add_le _ _) le_rfl
    _ ≤ ((u * |a|) * |b| + |a| * (u * |b|)) + (u * |a|) * (u * |b|) :=
          add_le_add (add_le_add h1 h2) h3
    _ = u * (2 + u) * (|a| * |b|) := by ring

/-- **Row normalization bounds `‖Y‖₂`** (Assumption 5.1).

If every row of `Y ∈ ℝ^{m×n}` has 2-norm at most `1`, then
`‖Y x‖₂ ≤ √m ‖x‖₂` for all `x`. The proof goes through `‖Y‖_F ≤ √m`. For a
sampled block, `m = sb`. -/
theorem rectOpNorm2Le_sqrt_card_of_row_norm_le {m n : ℕ} (Y : Fin m → Fin n → ℝ)
    (hrow : ∀ i, vecNorm2 (Y i) ≤ 1) :
    rectOpNorm2Le Y (Real.sqrt m) := by
  apply rectOpNorm2Le_of_frobNormRect_le
  have hsq : frobNormSqRect Y ≤ (m : ℝ) := by
    have hle : ∀ i : Fin m, (∑ j : Fin n, Y i j ^ 2) ≤ 1 := by
      intro i
      have h := hrow i
      have hsqeq : vecNorm2 (Y i) ^ 2 = ∑ j : Fin n, Y i j ^ 2 := vecNorm2_sq (Y i)
      nlinarith [vecNorm2_nonneg (Y i), hsqeq, h]
    calc
      frobNormSqRect Y = ∑ i : Fin m, ∑ j : Fin n, Y i j ^ 2 := rfl
      _ ≤ ∑ _i : Fin m, (1 : ℝ) := Finset.sum_le_sum (fun i _ => hle i)
      _ = (m : ℝ) := by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  calc
    frobNormRect Y = Real.sqrt (frobNormSqRect Y) := rfl
    _ ≤ Real.sqrt (m : ℝ) := Real.sqrt_le_sqrt hsq

/-! ## Strict block lower triangular part -/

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

/-! ## Nilpotency -/

/-- `M` has block gap `g` if every nonzero entry `(i, j)` satisfies
`j / b + g ≤ i / b`, that is, the block of `i` lies at least `g` blocks below
the block of `j`. -/
def BlockGap (b g : ℕ) {N : ℕ} (M : Fin N → Fin N → ℝ) : Prop :=
  ∀ i j : Fin N, M i j ≠ 0 → (j : ℕ) / b + g ≤ (i : ℕ) / b

/-- The identity matrix has block gap `0`. -/
theorem idMatrix_blockGap (b N : ℕ) : BlockGap b 0 (idMatrix N) := by
  intro i j h
  by_cases hij : i = j
  · subst hij; simp
  · simp [idMatrix, hij] at h

/-- The strict block lower triangular part has block gap `1`. -/
theorem strictBlockLower_blockGap (b : ℕ) {N : ℕ} (M : Fin N → Fin N → ℝ) :
    BlockGap b 1 (strictBlockLower b M) := by
  intro i j h
  by_cases hc : (j : ℕ) / b < (i : ℕ) / b
  · omega
  · simp [strictBlockLower, hc] at h

/-- Block gaps add under matrix multiplication. -/
theorem matMul_blockGap {N : ℕ} (b g1 g2 : ℕ) (A B : Fin N → Fin N → ℝ)
    (hA : BlockGap b g1 A) (hB : BlockGap b g2 B) :
    BlockGap b (g1 + g2) (matMul N A B) := by
  intro i j h
  by_contra hcon
  apply h
  simp only [matMul]
  apply Finset.sum_eq_zero
  intro k _
  by_cases hAk : A i k = 0
  · simp [hAk]
  · by_cases hBk : B k j = 0
    · simp [hBk]
    · exfalso
      have h1 := hA i k hAk
      have h2 := hB k j hBk
      omega

/-- The `k`-th power of a matrix with block gap `1` has block gap `k`. The
power `matPow` of the `LeanFpAnalysis` library satisfies `M^(k+1) = M * M^k`. -/
theorem matPow_blockGap {N : ℕ} (b : ℕ) (M : Fin N → Fin N → ℝ)
    (hM : BlockGap b 1 M) : ∀ k, BlockGap b k (matPow N M k) := by
  intro k
  induction k with
  | zero => rw [matPow_zero]; exact idMatrix_blockGap b N
  | succ k ih =>
      rw [matPow_succ]
      have hstep := matMul_blockGap b 1 k M (matPow N M k) hM ih
      rwa [Nat.add_comm] at hstep

/-- **Nilpotency of the strict block lower triangular part.** Over
`Fin (s * b)`,

  `(strictBlockLower b M)^s = 0`.

For `M = L_σ α |G|` this is `N^s = 0` in the proof of Theorem 5.6 (after
Eq. (20)), which makes `(I - N)⁻¹` in Eq. (6) a finite sum. -/
theorem matPow_strictBlockLower_eq_zero (s b : ℕ)
    (M : Fin (s * b) → Fin (s * b) → ℝ) :
    matPow (s * b) (strictBlockLower b M) s = fun _ _ => (0 : ℝ) := by
  have hgap : BlockGap b s (matPow (s * b) (strictBlockLower b M) s) :=
    matPow_blockGap b (strictBlockLower b M) (strictBlockLower_blockGap b M) s
  funext i j
  by_contra hne
  have hle := hgap i j hne
  have hi : (i : ℕ) / b < s := by
    rcases Nat.eq_zero_or_pos b with hb | hb
    · exfalso
      have hsb0 : s * b = 0 := by rw [hb, Nat.mul_zero]
      exact Nat.not_lt_zero _ (Nat.lt_of_lt_of_le i.isLt (le_of_eq hsb0))
    · exact (Nat.div_lt_iff_lt_mul hb).mpr i.isLt
  generalize (i : ℕ) / b = a at hle hi
  generalize (j : ℕ) / b = c at hle
  omega

/-! ## Error decomposition -/

/-- **2-norm of the error decomposition** (Eq. (22)).

If `errVec = α a + α b + c` componentwise with `α ≥ 0`, then

  `‖errVec‖₂ ≤ α ‖a‖₂ + α ‖b‖₂ + ‖c‖₂`.

In Eq. (22), `errVec = x̂⁽ˢ⁾ - x⁽ˢ⁾`, `a = Yᵀ ε`, `b = e_outer`, and
`c = e_AXPY`. The identity is the hypothesis `hid`. -/
theorem master_decomposition_bound {N : ℕ} (α : ℝ) (hα : 0 ≤ α)
    (a b c errVec : Fin N → ℝ)
    (hid : ∀ i, errVec i = α * a i + α * b i + c i) :
    vecNorm2 errVec ≤ α * vecNorm2 a + α * vecNorm2 b + vecNorm2 c := by
  have heq : errVec = fun i => α * a i + α * b i + c i := funext hid
  rw [heq]
  refine le_trans
    (vecNorm2_add3_le (fun i => α * a i) (fun i => α * b i) c) (le_of_eq ?_)
  simp only [vecNorm2_smul, abs_of_nonneg hα]

/-- **Error decomposition with the action of `Yᵀ` bounded** (Eq. (22)).

If `β` bounds the operator 2-norm of `Yᵀ` (`Yt`), then

  `‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ α β ‖ε‖₂ + α ‖e_outer‖₂ + ‖e_AXPY‖₂`.

This is the first inequality after Eq. (22) in the proof of Theorem 5.6, with
`β` in place of `‖Y‖₂`. Under Assumption 5.1, `β = √(sb)` is admissible
(`OuterIteration.rectOpNorm2_abs_Y_le_sqrt` in `Norms`). -/
theorem master_decomposition_rect {n p : ℕ} (α β : ℝ) (hα : 0 ≤ α)
    (Yt : Fin n → Fin p → ℝ) (eps : Fin p → ℝ)
    (e_outer e_AXPY errVec : Fin n → ℝ)
    (hβ : rectOpNorm2Le Yt β)
    (hid : ∀ i, errVec i = α * rectMatMulVec Yt eps i + α * e_outer i + e_AXPY i) :
    vecNorm2 errVec ≤
      α * β * vecNorm2 eps + α * vecNorm2 e_outer + vecNorm2 e_AXPY := by
  have h1 := master_decomposition_bound α hα (rectMatMulVec Yt eps) e_outer e_AXPY errVec hid
  calc
    vecNorm2 errVec
        ≤ α * vecNorm2 (rectMatMulVec Yt eps) + α * vecNorm2 e_outer
            + vecNorm2 e_AXPY := h1
    _ ≤ α * (β * vecNorm2 eps) + α * vecNorm2 e_outer + vecNorm2 e_AXPY := by
          have h3 : α * vecNorm2 (rectMatMulVec Yt eps) ≤ α * (β * vecNorm2 eps) :=
            mul_le_mul_of_nonneg_left (hβ eps) hα
          linarith
    _ = α * β * vecNorm2 eps + α * vecNorm2 e_outer + vecNorm2 e_AXPY := by ring

end SStep.CASGD
