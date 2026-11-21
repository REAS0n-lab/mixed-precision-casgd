-- SStep/CASGD/RowNorm.lean

import SStep.CASGD.CombinedSourceBounds

/-!
# Row-normalized data and the dot product with BF16 operands

* `rectOpNorm2Le_sqrt_card_of_row_norm_le`,
  `rectOpNorm2Le_transpose_sqrt_of_row_norm_le`: if every row of `Y ∈ ℝ^{m×n}`
  has 2-norm at most `1`, then `‖Y‖₂ ≤ √m` and `‖Yᵀ‖₂ ≤ √m`. For a sampled
  block, `m = sb`, and these are the bounds `‖Y‖₂ ≤ √(sb)` stated in
  Assumption 5.1.
* `bf16_fp32_dotProduct_error`: forward error of a dot product whose two
  operands carry a relative conversion error `u_BF16` and which is accumulated
  at unit roundoff `u_32`. It corresponds to the factor of Eq. (3) with both
  operands converted (`c = 2`).
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## BF16 operands with FP32 accumulation -/

/-- **Dot product with BF16 operands and FP32 accumulation** (compare
Eq. (3)).

Let `x̃`, `ỹ` be the converted operands, with `|x̃ - x| ≤ u_BF16 |x|` and
`|ỹ - y| ≤ u_BF16 |y|` componentwise (`u16` stands for `u_BF16`), and let the
dot product be accumulated in the model `fp32` with `n u_32 < 1`. Then

  `|fl_32(x̃ᵀỹ) - xᵀy| ≤ γ_n^{(u_32)} |x̃|ᵀ|ỹ| + u_BF16 (2 + u_BF16) |x|ᵀ|y|`.

Since `|x̃| ≤ (1 + u_BF16) |x|` and likewise for `ỹ`, the right-hand side is at
most `[(1 + u_BF16)² (1 + γ_n^{(u_32)}) - 1] |x|ᵀ|y|`, which is the factor of
Eq. (3) with `c = 2`. This last substitution is not part of the Lean statement.
With one operand converted (`ỹ = y`) the statement applies with the constant
`u_BF16 (2 + u_BF16)`, where Eq. (3) with `c = 1` has `u_BF16`. -/
theorem bf16_fp32_dotProduct_error (fp32 : FPModel) (u16 : ℝ) (hu16 : 0 ≤ u16)
    (n : ℕ) (x y xt yt : Fin n → ℝ)
    (hxs : ∀ i, |xt i - x i| ≤ u16 * |x i|) (hys : ∀ i, |yt i - y i| ≤ u16 * |y i|)
    (hγ : gammaValid fp32 n) :
    |fl_dotProduct fp32 n xt yt - ∑ i : Fin n, x i * y i| ≤
      gamma fp32 n * (∑ i : Fin n, |xt i| * |yt i|)
        + u16 * (2 + u16) * ∑ i : Fin n, |x i| * |y i| := by
  have hdot := dotProduct_error_bound fp32 n xt yt hγ
  have hstore :
      |(∑ i : Fin n, xt i * yt i) - ∑ i : Fin n, x i * y i| ≤
        u16 * (2 + u16) * ∑ i : Fin n, |x i| * |y i| := by
    rw [← Finset.sum_sub_distrib]
    calc
      |∑ i : Fin n, (xt i * yt i - x i * y i)|
          ≤ ∑ i : Fin n, |xt i * yt i - x i * y i| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i : Fin n, u16 * (2 + u16) * (|x i| * |y i|) :=
            Finset.sum_le_sum (fun i _ =>
              mul_storage_error u16 (x i) (y i) (xt i) (yt i) hu16 (hxs i) (hys i))
      _ = u16 * (2 + u16) * ∑ i : Fin n, |x i| * |y i| := by rw [Finset.mul_sum]
  calc
    |fl_dotProduct fp32 n xt yt - ∑ i : Fin n, x i * y i|
        = |(fl_dotProduct fp32 n xt yt - ∑ i : Fin n, xt i * yt i)
            + ((∑ i : Fin n, xt i * yt i) - ∑ i : Fin n, x i * y i)| := by
          rw [show fl_dotProduct fp32 n xt yt - ∑ i : Fin n, x i * y i
              = (fl_dotProduct fp32 n xt yt - ∑ i : Fin n, xt i * yt i)
                + ((∑ i : Fin n, xt i * yt i) - ∑ i : Fin n, x i * y i) from by ring]
    _ ≤ |fl_dotProduct fp32 n xt yt - ∑ i : Fin n, xt i * yt i|
          + |(∑ i : Fin n, xt i * yt i) - ∑ i : Fin n, x i * y i| := abs_add_le _ _
    _ ≤ gamma fp32 n * (∑ i : Fin n, |xt i| * |yt i|)
          + u16 * (2 + u16) * ∑ i : Fin n, |x i| * |y i| := add_le_add hdot hstore

/-! ## Row-normalized data (Assumption 5.1) -/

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

/-- The bound of `rectOpNorm2Le_sqrt_card_of_row_norm_le` for the transpose:
if every row of `Y ∈ ℝ^{m×n}` has 2-norm at most `1`, then
`‖Yᵀ d‖₂ ≤ √m ‖d‖₂` for all `d`. With `m = sb` this gives `β = √(sb)` in
`master_decomposition_rect`. -/
theorem rectOpNorm2Le_transpose_sqrt_of_row_norm_le {m n : ℕ} (Y : Fin m → Fin n → ℝ)
    (hrow : ∀ i, vecNorm2 (Y i) ≤ 1) :
    rectOpNorm2Le (fun i j => Y j i) (Real.sqrt m) := by
  apply rectOpNorm2Le_of_frobNormRect_le
  have hsq : frobNormSqRect (fun (i : Fin n) (j : Fin m) => Y j i) ≤ (m : ℝ) := by
    calc
      frobNormSqRect (fun (i : Fin n) (j : Fin m) => Y j i)
          = ∑ i : Fin n, ∑ j : Fin m, Y j i ^ 2 := rfl
      _ = ∑ j : Fin m, ∑ i : Fin n, Y j i ^ 2 := Finset.sum_comm
      _ ≤ ∑ _j : Fin m, (1 : ℝ) := by
            apply Finset.sum_le_sum; intro j _
            have h := hrow j
            have hsqeq : vecNorm2 (Y j) ^ 2 = ∑ i : Fin n, Y j i ^ 2 := vecNorm2_sq (Y j)
            nlinarith [vecNorm2_nonneg (Y j), hsqeq, h]
      _ = (m : ℝ) := by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  calc
    frobNormRect (fun (i : Fin n) (j : Fin m) => Y j i)
        = Real.sqrt (frobNormSqRect (fun (i : Fin n) (j : Fin m) => Y j i)) := rfl
    _ ≤ Real.sqrt (m : ℝ) := Real.sqrt_le_sqrt hsq

end SStep.CASGD
