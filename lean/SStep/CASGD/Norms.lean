-- SStep/CASGD/Norms.lean

import SStep.CASGD.LocalModel

/-!
# Exact operator 2-norms and the consequences of Assumption 5.1

Theorem 5.6 is stated with the exact norms `K_s = ‖(I - L_σ α |G_L|)⁻¹‖₂`
(Eq. (6)), `‖H_L‖₂`, `‖Y‖₂`, and `β_Y = ‖|Y|‖₂`. In `LocalModel.lean` the
operator 2-norm is the infimum `opNorm2`, `rectOpNorm2` of the admissible
constants. This module proves:

* The infimum is attained, is nonnegative, and is the least admissible
  constant (`rectOpNorm2Le_rectOpNorm2`, `rectOpNorm2_nonneg`,
  `rectOpNorm2_le_of_rectOpNorm2Le`, and the square analogues).
* `‖Mᵀ‖₂ = ‖M‖₂` (`rectOpNorm2_finiteTranspose`).
* Monotonicity under an entrywise majorant (`rectOpNorm2_le_of_abs_entry_le`,
  `opNorm2_le_of_abs_entry_le`) and `‖M‖₂ ≤ ‖M‖_F`
  (`rectOpNorm2_le_frobNormRect`).
* The chain `‖Y‖₂ ≤ β_Y ≤ ‖Y‖_F ≤ √(sb)` in the statement of Theorem 5.6
  (`rectOpNorm2_le_rectOpNorm2_abs`, `rectOpNorm2_abs_le_frobNormRect`,
  `frobNormRect_le_sqrt_card_of_row_norm_le`).
* The remaining consequences of Assumption 5.1: `‖Y‖₂ ≤ √(sb)`, `|G_ij| ≤ 1`,
  `‖G‖_F ≤ sb`, and `‖G_L‖_F ≤ sb` for `G = YYᵀ`.
* For an `OuterIteration`, the four norm hypotheses of Theorem 5.6 with the
  exact norms as constants.

In the statements about Assumption 5.1, the row-norm bound is a hypothesis on
the rows of the sampled block `Y`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## The infimum is attained -/

/-- `‖M‖₂ ≤ c` for every constant `c ≥ 0` with `‖M x‖₂ ≤ c ‖x‖₂` for all `x`. -/
theorem rectOpNorm2_le_of_rectOpNorm2Le {m n : ℕ} {M : Fin m → Fin n → ℝ} {c : ℝ}
    (hc : 0 ≤ c) (hM : rectOpNorm2Le M c) : rectOpNorm2 M ≤ c :=
  csInf_le ⟨0, fun _ h => h.1⟩ ⟨hc, hM⟩

/-- The set of admissible constants in the definition of `rectOpNorm2` contains
`‖M‖_F`. -/
private lemma rectOpNorm2_set_nonempty {m n : ℕ} (M : Fin m → Fin n → ℝ) :
    {c : ℝ | 0 ≤ c ∧ rectOpNorm2Le M c}.Nonempty :=
  ⟨frobNormRect M, frobNormRect_nonneg M, rectOpNorm2Le_of_frobNormRect_le M le_rfl⟩

/-- `0 ≤ ‖M‖₂`. -/
theorem rectOpNorm2_nonneg {m n : ℕ} (M : Fin m → Fin n → ℝ) : 0 ≤ rectOpNorm2 M :=
  le_csInf (rectOpNorm2_set_nonempty M) fun _ h => h.1

/-- The infimum in the definition of `rectOpNorm2` is attained:
`‖M x‖₂ ≤ ‖M‖₂ ‖x‖₂` for all `x`. -/
theorem rectOpNorm2Le_rectOpNorm2 {m n : ℕ} (M : Fin m → Fin n → ℝ) :
    rectOpNorm2Le M (rectOpNorm2 M) := by
  intro x
  rcases (vecNorm2_nonneg x).eq_or_lt with hx | hx
  · obtain ⟨c, -, hc⟩ := rectOpNorm2_set_nonempty M
    have h := hc x
    rw [← hx, mul_zero] at h ⊢
    exact h
  · rw [← div_le_iff₀ hx]
    exact le_csInf (rectOpNorm2_set_nonempty M) fun c hc => (div_le_iff₀ hx).mpr (hc.2 x)

/-- Square case of `rectOpNorm2_le_of_rectOpNorm2Le`. -/
theorem opNorm2_le_of_opNorm2Le {n : ℕ} {M : Fin n → Fin n → ℝ} {c : ℝ}
    (hc : 0 ≤ c) (hM : opNorm2Le M c) : opNorm2 M ≤ c :=
  rectOpNorm2_le_of_rectOpNorm2Le hc hM

/-- Square case of `rectOpNorm2_nonneg`. -/
theorem opNorm2_nonneg {n : ℕ} (M : Fin n → Fin n → ℝ) : 0 ≤ opNorm2 M :=
  rectOpNorm2_nonneg M

/-- Square case of `rectOpNorm2Le_rectOpNorm2`: `‖M x‖₂ ≤ ‖M‖₂ ‖x‖₂` for all
`x`. -/
theorem opNorm2Le_opNorm2 {n : ℕ} (M : Fin n → Fin n → ℝ) : opNorm2Le M (opNorm2 M) :=
  rectOpNorm2Le_rectOpNorm2 M

/-! ## Transpose, entrywise majorants, and the Frobenius norm -/

/-- `‖Mᵀ y‖₂ ≤ ‖M‖₂ ‖y‖₂` for all `y`. -/
theorem rectOpNorm2Le_finiteTranspose_rectOpNorm2 {m n : ℕ} (M : Fin m → Fin n → ℝ) :
    rectOpNorm2Le (finiteTranspose M) (rectOpNorm2 M) :=
  rectOpNorm2Le_finiteTranspose_of_rectOpNorm2Le M (rectOpNorm2_nonneg M)
    (rectOpNorm2Le_rectOpNorm2 M)

/-- `‖Mᵀ‖₂ = ‖M‖₂`. -/
theorem rectOpNorm2_finiteTranspose {m n : ℕ} (M : Fin m → Fin n → ℝ) :
    rectOpNorm2 (finiteTranspose M) = rectOpNorm2 M :=
  le_antisymm
    (rectOpNorm2_le_of_rectOpNorm2Le (rectOpNorm2_nonneg M)
      (rectOpNorm2Le_finiteTranspose_rectOpNorm2 M))
    (rectOpNorm2_le_of_rectOpNorm2Le (rectOpNorm2_nonneg (finiteTranspose M))
      (rectOpNorm2Le_finiteTranspose_rectOpNorm2 (finiteTranspose M)))

/-- If `|E_ij| ≤ B_ij` for all `i, j`, then `‖E‖₂ ≤ ‖B‖₂`. -/
theorem rectOpNorm2_le_of_abs_entry_le {m n : ℕ} {E B : Fin m → Fin n → ℝ}
    (h : ∀ i j, |E i j| ≤ B i j) : rectOpNorm2 E ≤ rectOpNorm2 B :=
  rectOpNorm2_le_of_rectOpNorm2Le (rectOpNorm2_nonneg B)
    (rectOpNorm2Le_of_abs_entry_le h (rectOpNorm2Le_rectOpNorm2 B))

/-- Square case of `rectOpNorm2_le_of_abs_entry_le`. With `E = G_L` and
`B = H_L` it gives `‖G_L‖₂ ≤ ‖H_L‖₂`. -/
theorem opNorm2_le_of_abs_entry_le {n : ℕ} {E B : Fin n → Fin n → ℝ}
    (h : ∀ i j, |E i j| ≤ B i j) : opNorm2 E ≤ opNorm2 B :=
  rectOpNorm2_le_of_abs_entry_le h

/-- `‖Y‖₂ ≤ ‖|Y|‖₂`, the inequality `‖Y‖₂ ≤ β_Y` in the statement of
Theorem 5.6. -/
theorem rectOpNorm2_le_rectOpNorm2_abs {m n : ℕ} (Y : Fin m → Fin n → ℝ) :
    rectOpNorm2 Y ≤ rectOpNorm2 (fun i k => |Y i k|) :=
  rectOpNorm2_le_of_abs_entry_le fun _ _ => le_rfl

/-- `‖M‖₂ ≤ ‖M‖_F`. -/
theorem rectOpNorm2_le_frobNormRect {m n : ℕ} (M : Fin m → Fin n → ℝ) :
    rectOpNorm2 M ≤ frobNormRect M :=
  rectOpNorm2_le_of_rectOpNorm2Le (frobNormRect_nonneg M)
    (rectOpNorm2Le_of_frobNormRect_le M le_rfl)

/-- `‖|Y|‖₂ ≤ ‖Y‖_F`, the inequality `β_Y ≤ ‖Y‖_F` in the statement of
Theorem 5.6. The Frobenius norm is invariant under entrywise absolute
values. -/
theorem rectOpNorm2_abs_le_frobNormRect {m n : ℕ} (Y : Fin m → Fin n → ℝ) :
    rectOpNorm2 (fun i k => |Y i k|) ≤ frobNormRect Y :=
  (rectOpNorm2_le_frobNormRect _).trans_eq (frobNormRect_abs Y)

/-! ## Consequences of Assumption 5.1 -/

section RowNorm

variable {N n : ℕ} (Y : Fin N → Fin n → ℝ)

/-- **Assumption 5.1, `‖Y‖_F ≤ √(sb)`.** If every row of `Y ∈ ℝ^{N×n}` has
2-norm at most `1` (hypothesis), then `‖Y‖_F ≤ √N`. For a sampled block,
`N = sb`. -/
theorem frobNormRect_le_sqrt_card_of_row_norm_le (hrow : ∀ i, vecNorm2 (Y i) ≤ 1) :
    frobNormRect Y ≤ Real.sqrt N := by
  refine Real.sqrt_le_sqrt ?_
  calc
    frobNormSqRect Y = ∑ i : Fin N, vecNorm2 (Y i) ^ 2 := by
      simp only [vecNorm2_sq]; rfl
    _ ≤ ∑ _i : Fin N, (1 : ℝ) :=
      Finset.sum_le_sum fun i _ => pow_le_one₀ (vecNorm2_nonneg (Y i)) (hrow i)
    _ = (N : ℝ) := by simp

/-- **Assumption 5.1, `β_Y ≤ √(sb)`.** If every row of `Y ∈ ℝ^{N×n}` has
2-norm at most `1` (hypothesis), then `‖|Y|‖₂ ≤ √N`. This is the end of the
chain `‖Y‖₂ ≤ β_Y ≤ ‖Y‖_F ≤ √(sb)` in the statement of Theorem 5.6. -/
theorem rectOpNorm2_abs_le_sqrt_card_of_row_norm_le (hrow : ∀ i, vecNorm2 (Y i) ≤ 1) :
    rectOpNorm2 (fun i k => |Y i k|) ≤ Real.sqrt N :=
  (rectOpNorm2_abs_le_frobNormRect Y).trans (frobNormRect_le_sqrt_card_of_row_norm_le Y hrow)

/-- **Assumption 5.1, `‖Y‖₂ ≤ √(sb)`.** If every row of `Y ∈ ℝ^{N×n}` has
2-norm at most `1` (hypothesis), then `‖Y‖₂ ≤ √N`. -/
theorem rectOpNorm2_le_sqrt_card_of_row_norm_le (hrow : ∀ i, vecNorm2 (Y i) ≤ 1) :
    rectOpNorm2 Y ≤ Real.sqrt N :=
  (rectOpNorm2_le_rectOpNorm2_abs Y).trans (rectOpNorm2_abs_le_sqrt_card_of_row_norm_le Y hrow)

/-- If every row of `Y` has 2-norm at most `1` (hypothesis), then every entry
of the Gram matrix `G = YYᵀ` satisfies `|G_ij| ≤ 1` (Cauchy–Schwarz). -/
theorem abs_gram_entry_le_one (hrow : ∀ i, vecNorm2 (Y i) ≤ 1) (i j : Fin N) :
    |∑ k : Fin n, Y i k * Y j k| ≤ 1 :=
  (abs_vecInnerProduct_le_vecNorm2_mul (Y i) (Y j)).trans
    (mul_le_one₀ (hrow i) (vecNorm2_nonneg (Y j)) (hrow j))

/-- **Assumption 5.1, `‖G‖_F ≤ sb`.** If every row of `Y ∈ ℝ^{N×n}` has 2-norm
at most `1` (hypothesis), then `‖YYᵀ‖_F ≤ N`. For a sampled block, `N = sb`. -/
theorem frobNormRect_gram_le_card (hrow : ∀ i, vecNorm2 (Y i) ≤ 1) :
    frobNormRect (fun i j : Fin N => ∑ k : Fin n, Y i k * Y j k) ≤ N := by
  have h := frobNormRect_le_sqrt_mul_nat_of_entry_abs_le
    (fun i j : Fin N => ∑ k : Fin n, Y i k * Y j k) zero_le_one (abs_gram_entry_le_one Y hrow)
  rwa [mul_one, Real.sqrt_mul_self (Nat.cast_nonneg N)] at h

/-- The strict block lower triangular part has at most the Frobenius norm of
the matrix: `‖M_L‖_F ≤ ‖M‖_F`. -/
theorem frobNormRect_strictBlockLower_le (b : ℕ) (M : Fin N → Fin N → ℝ) :
    frobNormRect (strictBlockLower b M) ≤ frobNormRect M := by
  rw [← frobNormRect_abs M]
  refine frobNormRect_le_of_entry_abs_le _ _ (fun _ _ => abs_nonneg _) fun i j => ?_
  unfold strictBlockLower
  split_ifs
  · exact le_rfl
  · simp

/-- **Assumption 5.1, `‖G_L‖_F ≤ sb`.** If every row of `Y ∈ ℝ^{N×n}` has
2-norm at most `1` (hypothesis), then the strict block lower triangular part of
`G = YYᵀ` satisfies `‖G_L‖_F ≤ N`, for every block size `b`. For a sampled
block, `N = sb`. -/
theorem frobNormRect_strictBlockLower_gram_le_card (b : ℕ)
    (hrow : ∀ i, vecNorm2 (Y i) ≤ 1) :
    frobNormRect (strictBlockLower b fun i j : Fin N => ∑ k : Fin n, Y i k * Y j k) ≤ N :=
  (frobNormRect_strictBlockLower_le b _).trans (frobNormRect_gram_le_card Y hrow)

end RowNorm

/-! ## The norm hypotheses of Theorem 5.6 for one outer iteration -/

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

/-- The hypothesis on `K_s` in Theorem 5.6 holds with the exact norm
`K_s = ‖∑_{k<s} N^k‖₂`, `N = L_σ α |G_L|`. Since `N^s = 0`
(`matPow_strictBlockLower_eq_zero`), the sum is `(I - N)⁻¹` of Eq. (6). -/
theorem opNorm2Le_neumannSum_Nmat (Lσ : ℝ) :
    opNorm2Le (neumannSum (s * b) (D.Nmat Lσ) (s - 1))
      (opNorm2 (neumannSum (s * b) (D.Nmat Lσ) (s - 1))) :=
  opNorm2Le_opNorm2 _

/-- The hypothesis on `‖H_L‖₂` in Theorem 5.6 holds with the exact norm. -/
theorem opNorm2Le_H_L : opNorm2Le D.H_L (opNorm2 D.H_L) :=
  opNorm2Le_opNorm2 _

/-- The hypothesis on `‖Y‖₂` in Theorem 5.6, which is a bound on `Yᵀ`, holds
with the exact norm `‖Y‖₂`. -/
theorem rectOpNorm2Le_transpose_Y :
    rectOpNorm2Le (finiteTranspose D.Y) (rectOpNorm2 D.Y) :=
  rectOpNorm2Le_finiteTranspose_rectOpNorm2 D.Y

/-- The hypothesis on `β_Y` in Theorem 5.6, which is a bound on `|Y|ᵀ`, holds
with the exact norm `β_Y = ‖|Y|‖₂`. -/
theorem rectOpNorm2Le_transpose_abs_Y :
    rectOpNorm2Le (fun (k : Fin n) (i : Fin (s * b)) => |D.Y i k|)
      (rectOpNorm2 (fun (i : Fin (s * b)) (k : Fin n) => |D.Y i k|)) :=
  rectOpNorm2Le_finiteTranspose_rectOpNorm2 fun (i : Fin (s * b)) (k : Fin n) => |D.Y i k|

/-- `‖Y‖₂ ≤ β_Y` for the sampled block of the outer iteration (statement of
Theorem 5.6). -/
theorem rectOpNorm2_Y_le_rectOpNorm2_abs_Y :
    rectOpNorm2 D.Y ≤ rectOpNorm2 (fun (i : Fin (s * b)) (k : Fin n) => |D.Y i k|) :=
  rectOpNorm2_le_rectOpNorm2_abs D.Y

/-- `β_Y ≤ √(sb)` for the sampled block of the outer iteration, if every row
of `Y` has 2-norm at most `1` (Assumption 5.1, a hypothesis here). -/
theorem rectOpNorm2_abs_Y_le_sqrt (hrow : ∀ i, vecNorm2 (D.Y i) ≤ 1) :
    rectOpNorm2 (fun (i : Fin (s * b)) (k : Fin n) => |D.Y i k|)
      ≤ Real.sqrt ((s * b : ℕ) : ℝ) :=
  rectOpNorm2_abs_le_sqrt_card_of_row_norm_le D.Y hrow

end OuterIteration

end SStep.CASGD
