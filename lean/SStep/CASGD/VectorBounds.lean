-- SStep/CASGD/VectorBounds.lean

import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import LeanFpAnalysis.FP.Analysis.Rounding
import LeanFpAnalysis.FP.Analysis.MatrixAlgebra

/-!
# Elementary bounds used in the local error analysis

* `vecNorm2_add3_le`: the triangle inequality in the 2-norm for three vectors.
* `scaled_error_vecNorm2`: a componentwise bound `|e_i| ≤ c S_i` gives
  `‖e‖₂ ≤ c ‖S‖₂`.
* `mul_storage_error`: the product of two stored scalars, each with relative
  error at most `u`, has relative error at most `2u + u²`. This is the factor
  `(1 + u_A)² - 1` in the proof of Lemma A.1(ii).
* `rectOpNorm2Le_sqrt_card_of_row_norm_le`: if every row of `Y ∈ ℝ^{m×n}` has
  2-norm at most `1`, then `‖Y v‖₂ ≤ √m ‖v‖₂`. For a sampled block, `m = sb`,
  and this is the bound `‖Y‖₂ ≤ √(sb)` of Assumption 5.1.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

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

end SStep.CASGD
