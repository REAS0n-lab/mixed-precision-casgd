-- SStep/CASGD/CombinedSourceBounds.lean

import SStep.CASGD.PerSourceBounds

/-!
# Margin, Gram matrix, and residual error bounds in the 2-norm

This file combines the kernel bounds of `PerSourceBounds.lean` with two further
error sources from the proof of Lemma A.1:

* feature storage, where the stored block satisfies `|Ỹ - Y| ≤ u_A |Y|`
  entrywise (Section 3.2) and the storage terms are derived from this model;
* the AllReduce, whose error enters as a componentwise hypothesis in the
  manner of Assumption 5.3.

The contributions are added with the triangle inequality in the 2-norm.

## Main results

* `margin_source_bound`, `margin_source_bound_slots`: bounds on the margin
  error `q_r = r̂ - Yx`, corresponding to Lemma A.1(i).
* `gram_source_bound`: bound on the error of the Gram matrix applied to `d`,
  corresponding to Lemma A.1(ii). It uses `gram_storage_apply_error_vecNorm2`
  and the scalar bound `mul_storage_error`.
* `residual_source_bound`: `‖e_σ‖₂ ≤ √(sb) C_δ u_σ D_δ`, which is Lemma A.1(iv).
* Auxiliary lemmas `vecNorm2_add3_le`, `scaled_error_vecNorm2`,
  `storage_apply_error_vecNorm2`, and `vecNorm2_const_bound`.

## Relation to Lemma A.1(i) and (ii)

The margin and Gram matrix bounds are not the statements of Lemma A.1(i) and
(ii). They differ as follows.

* The computation is modeled as one product over all `n` columns followed by an
  additive reduction error. The rank-local slabs of the block-column partition
  are not modeled.
* The hypothesis on the reduction error is relative to the exact-operand
  majorants `|Y| |x|` and `(|Y| |Y|ᵀ) |d|`. Eq. (5) is relative to the sum of
  the absolute values of the computed rank-local contributions.
* The kernel term keeps the stored operands `|Ỹ|` and is not reduced to
  `(1 + u_A) |Y|`.
* The Gram matrix bound concerns the full matrix `YYᵀ` without the factor `α`.
  `strictBlockLower_apply_bound_scaled` in `BlockStructure.lean` gives the
  passage to the strict block lower triangular part.

To first order in the unit roundoffs the coefficients agree with `θ_r` and
`θ_G` of Eq. (8); the higher-order terms differ. `KernelBounds` proves
Lemma A.1(i) and (ii) with the constants of Eq. (8), and `CorrectionBound`
proves Lemma A.1(iii).

## Proof technique

In the margin bounds the term `fl_matVec fp m n Ytil x` is replaced by an opaque
variable (`set ... ; clear_value`) before the error is regrouped, so that
`ring` and unification do not unfold its definition. For the same reason the
triangle inequality is applied through `vecNorm2_add3_le` with explicit
summands.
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

/-- **Feature-storage error in a matrix-vector product, 2-norm.**

If the stored matrix satisfies `|Ã - A| ≤ u |A|` entrywise (Section 3.2), then

  `‖(Ã - A) x‖₂ ≤ u ‖|A| |x|‖₂`.

With `A = Y` and `u = u_A` this is the storage term in the proof of
Lemma A.1(i). -/
theorem storage_apply_error_vecNorm2 {m n : ℕ} (u : ℝ) (hu : 0 ≤ u)
    (A Atil : Fin m → Fin n → ℝ) (x : Fin n → ℝ)
    (hstore : ∀ i j, |Atil i j - A i j| ≤ u * |A i j|) :
    vecNorm2 (fun i : Fin m => ∑ j : Fin n, (Atil i j - A i j) * x j) ≤
      u * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |A i j| * |x j|) := by
  have hentry : ∀ i : Fin m,
      |∑ j : Fin n, (Atil i j - A i j) * x j| ≤
        (fun i : Fin m => u * ∑ j : Fin n, |A i j| * |x j|) i := by
    intro i
    calc
      |∑ j : Fin n, (Atil i j - A i j) * x j|
          ≤ ∑ j : Fin n, |(Atil i j - A i j) * x j| :=
            Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j : Fin n, |Atil i j - A i j| * |x j| := by
            apply Finset.sum_congr rfl; intro j _; rw [abs_mul]
      _ ≤ ∑ j : Fin n, (u * |A i j|) * |x j| := by
            apply Finset.sum_le_sum; intro j _
            exact mul_le_mul_of_nonneg_right (hstore i j) (abs_nonneg _)
      _ = u * ∑ j : Fin n, |A i j| * |x j| := by
            rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro j _; ring
  calc
    vecNorm2 (fun i : Fin m => ∑ j : Fin n, (Atil i j - A i j) * x j)
        ≤ vecNorm2 (fun i : Fin m => u * ∑ j : Fin n, |A i j| * |x j|) :=
          vecNorm2_le_of_abs_le _ _ hentry
    _ = |u| * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |A i j| * |x j|) :=
          vecNorm2_smul u (fun i : Fin m => ∑ j : Fin n, |A i j| * |x j|)
    _ = u * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |A i j| * |x j|) := by
          rw [abs_of_nonneg hu]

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

/-- **Feature-storage error in the Gram matrix applied to a vector, 2-norm.**

If the stored block satisfies `|Ỹ - Y| ≤ u |Y|` entrywise, then

  `‖(ỸỸᵀ - YYᵀ) d‖₂ ≤ u(2 + u) ‖(|Y| |Y|ᵀ) |d|‖₂`.

With `u = u_A` this is the storage step
`|ỸỸᵀ - YYᵀ| ≤ [(1 + u_A)² - 1] |Y| |Y|ᵀ` in the proof of Lemma A.1(ii),
applied to `d` for the full matrix. -/
theorem gram_storage_apply_error_vecNorm2 {m n : ℕ} (u : ℝ) (hu : 0 ≤ u)
    (Y Ytil : Fin m → Fin n → ℝ) (d : Fin m → ℝ)
    (hstore : ∀ i k, |Ytil i k - Y i k| ≤ u * |Y i k|) :
    vecNorm2 (fun i : Fin m =>
        ∑ j : Fin m,
          ((∑ k : Fin n, Ytil i k * Ytil j k)
            - ∑ k : Fin n, Y i k * Y j k) * d j) ≤
      u * (2 + u) * vecNorm2 (fun i : Fin m =>
        ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|) := by
  have hu2 : 0 ≤ u * (2 + u) := mul_nonneg hu (by linarith)
  -- entrywise bound on `ỸỸᵀ - YYᵀ`, summed over the inner index
  have hinner : ∀ i j : Fin m,
      |(∑ k : Fin n, Ytil i k * Ytil j k) - ∑ k : Fin n, Y i k * Y j k| ≤
        u * (2 + u) * ∑ k : Fin n, |Y i k| * |Y j k| := by
    intro i j
    rw [← Finset.sum_sub_distrib]
    calc
      |∑ k : Fin n, (Ytil i k * Ytil j k - Y i k * Y j k)|
          ≤ ∑ k : Fin n, |Ytil i k * Ytil j k - Y i k * Y j k| :=
            Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ k : Fin n, u * (2 + u) * (|Y i k| * |Y j k|) := by
            apply Finset.sum_le_sum; intro k _
            exact mul_storage_error u (Y i k) (Y j k) (Ytil i k) (Ytil j k)
              hu (hstore i k) (hstore j k)
      _ = u * (2 + u) * ∑ k : Fin n, |Y i k| * |Y j k| := by
            rw [Finset.mul_sum]
  -- apply to `d` and take the 2-norm
  have hentry : ∀ i : Fin m,
      |∑ j : Fin m,
          ((∑ k : Fin n, Ytil i k * Ytil j k)
            - ∑ k : Fin n, Y i k * Y j k) * d j| ≤
        (fun i : Fin m =>
          u * (2 + u) *
            ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|) i := by
    intro i
    calc
      |∑ j : Fin m,
          ((∑ k : Fin n, Ytil i k * Ytil j k)
            - ∑ k : Fin n, Y i k * Y j k) * d j|
          ≤ ∑ j : Fin m,
              |((∑ k : Fin n, Ytil i k * Ytil j k)
                - ∑ k : Fin n, Y i k * Y j k) * d j| :=
            Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j : Fin m,
              |(∑ k : Fin n, Ytil i k * Ytil j k)
                - ∑ k : Fin n, Y i k * Y j k| * |d j| := by
            apply Finset.sum_congr rfl; intro j _; rw [abs_mul]
      _ ≤ ∑ j : Fin m,
              (u * (2 + u) * ∑ k : Fin n, |Y i k| * |Y j k|) * |d j| := by
            apply Finset.sum_le_sum; intro j _
            exact mul_le_mul_of_nonneg_right (hinner i j) (abs_nonneg _)
      _ = u * (2 + u) *
              ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j| := by
            rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro j _; ring
  calc
    vecNorm2 (fun i : Fin m =>
        ∑ j : Fin m,
          ((∑ k : Fin n, Ytil i k * Ytil j k)
            - ∑ k : Fin n, Y i k * Y j k) * d j)
        ≤ vecNorm2 (fun i : Fin m =>
            u * (2 + u) *
              ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|) :=
          vecNorm2_le_of_abs_le _ _ hentry
    _ = |u * (2 + u)| * vecNorm2 (fun i : Fin m =>
            ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|) :=
          vecNorm2_smul (u * (2 + u))
            (fun i : Fin m =>
              ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|)
    _ = u * (2 + u) * vecNorm2 (fun i : Fin m =>
            ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|) := by
          rw [abs_of_nonneg hu2]

/-- **Margin error bound** (compare Lemma A.1(i), Eq. (16)).

The computed margin is modeled as `r̂ = fl(Ỹ x) + e_ar`. Here `Ỹ` is the stored
block with `|Ỹ - Y| ≤ u |Y|` entrywise, and `e_ar` is the reduction error with
`|e_ar| ≤ C u |Y| |x|` componentwise. Then `q_r = r̂ - Yx` satisfies

  `‖q_r‖₂ ≤ γ_n ‖|Ỹ| |x|‖₂ + (1 + C) u ‖|Y| |x|‖₂`.

The first term is the GEMV rounding on the stored block. The second collects
feature storage (`u`) and the AllReduce (`C u`). One unit roundoff is used for
the kernel, the storage, and the reduction; `margin_source_bound_slots`
separates them.

With `T_r = ‖|Y| |x|‖₂`, the first-order coefficient `γ_n + u + C u` is that of
`θ_r` in Eq. (8) for `φ_r = γ_n` and `κ_AR,r = C u`. The statement differs from
Lemma A.1(i) in the higher-order terms, in the form of the hypothesis on
`e_ar`, and in modeling one GEMV over all `n` columns; see the module
docstring. -/
theorem margin_source_bound (fp : FPModel) (m n : ℕ) (C : ℝ)
    (Y Ytil : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (e_ar : Fin m → ℝ)
    (hn : gammaValid fp n) (hC : 0 ≤ C)
    (hstore : ∀ i j, |Ytil i j - Y i j| ≤ fp.u * |Y i j|)
    (har : ∀ i, |e_ar i| ≤ C * fp.u * ∑ j : Fin n, |Y i j| * |x j|) :
    vecNorm2 (fun i : Fin m =>
        fl_matVec fp m n Ytil x i + e_ar i - ∑ j : Fin n, Y i j * x j) ≤
      gamma fp n * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |Ytil i j| * |x j|)
        + (1 + C) * fp.u *
            vecNorm2 (fun i : Fin m => ∑ j : Fin n, |Y i j| * |x j|) := by
  have hu : 0 ≤ fp.u := fp.u_nonneg
  -- kernel, storage, and reduction bounds, stated before `set` so that `F` is substituted in them
  have hgemv := matVec_error_bound_vecNorm2 fp m n Ytil x hn
  have hstor := storage_apply_error_vecNorm2 fp.u hu Y Ytil x hstore
  have harn := scaled_error_vecNorm2 (C * fp.u) (mul_nonneg hC hu) e_ar
      (fun i : Fin m => ∑ j : Fin n, |Y i j| * |x j|) har
  have hsum : ∀ i : Fin m,
      (∑ j : Fin n, (Ytil i j - Y i j) * x j) =
        (∑ j : Fin n, Ytil i j * x j) - ∑ j : Fin n, Y i j * x j := by
    intro i
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro j _; rw [sub_mul]
  -- replace `fl_matVec fp m n Ytil x` by an opaque variable
  set F := fl_matVec fp m n Ytil x with hF
  clear_value F
  -- split the error into kernel, storage, and reduction parts
  have heq :
      (fun i : Fin m => F i + e_ar i - ∑ j : Fin n, Y i j * x j) =
        (fun i : Fin m =>
          (F i - ∑ j : Fin n, Ytil i j * x j)
            + (∑ j : Fin n, (Ytil i j - Y i j) * x j) + e_ar i) := by
    funext i
    rw [hsum i]
    ring
  rw [heq]
  -- abstract the constants and norms so that the last step is an identity over the reals
  set g := gamma fp n with hg
  set u2 := fp.u with hu2
  set p := vecNorm2 (fun i : Fin m => ∑ j : Fin n, |Ytil i j| * |x j|) with hp
  set q := vecNorm2 (fun i : Fin m => ∑ j : Fin n, |Y i j| * |x j|) with hq
  clear_value g u2 p q
  -- triangle inequality with explicit summands
  refine le_trans (vecNorm2_add3_le
      (fun i : Fin m => F i - ∑ j : Fin n, Ytil i j * x j)
      (fun i : Fin m => ∑ j : Fin n, (Ytil i j - Y i j) * x j)
      e_ar) ?_
  refine le_trans (add_le_add (add_le_add hgemv hstor) harn) ?_
  apply le_of_eq
  ring

/-- Margin error bound with separate unit roundoffs: `fp_r.u` for the base
margin GEMV (`u_r`), `uA` for feature storage (`u_A`), and `uARr` for the margin
AllReduce (`u_AR,r`). With `T_r = ‖|Y| |x|‖₂`,

  `‖q_r‖₂ ≤ γ_n^{(u_r)} ‖|Ỹ| |x|‖₂ + u_A T_r + C u_AR,r T_r`.

The remarks on `margin_source_bound` apply. -/
theorem margin_source_bound_slots (fp_r : FPModel) (m n : ℕ) (C uA uARr : ℝ)
    (Y Ytil : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (e_ar : Fin m → ℝ)
    (hn : gammaValid fp_r n) (hC : 0 ≤ C) (huA : 0 ≤ uA) (huARr : 0 ≤ uARr)
    (hstore : ∀ i j, |Ytil i j - Y i j| ≤ uA * |Y i j|)
    (har : ∀ i, |e_ar i| ≤ C * uARr * ∑ j : Fin n, |Y i j| * |x j|) :
    vecNorm2 (fun i : Fin m =>
        fl_matVec fp_r m n Ytil x i + e_ar i - ∑ j : Fin n, Y i j * x j) ≤
      gamma fp_r n * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |Ytil i j| * |x j|)
        + uA * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |Y i j| * |x j|)
        + C * uARr * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |Y i j| * |x j|) := by
  have hgemv := matVec_error_bound_vecNorm2 fp_r m n Ytil x hn
  have hstor := storage_apply_error_vecNorm2 uA huA Y Ytil x hstore
  have harn := scaled_error_vecNorm2 (C * uARr) (mul_nonneg hC huARr) e_ar
      (fun i : Fin m => ∑ j : Fin n, |Y i j| * |x j|) har
  have hsum : ∀ i : Fin m,
      (∑ j : Fin n, (Ytil i j - Y i j) * x j) =
        (∑ j : Fin n, Ytil i j * x j) - ∑ j : Fin n, Y i j * x j := by
    intro i
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro j _; rw [sub_mul]
  set F := fl_matVec fp_r m n Ytil x with hF
  clear_value F
  have heq :
      (fun i : Fin m => F i + e_ar i - ∑ j : Fin n, Y i j * x j) =
        (fun i : Fin m =>
          (F i - ∑ j : Fin n, Ytil i j * x j)
            + (∑ j : Fin n, (Ytil i j - Y i j) * x j) + e_ar i) := by
    funext i
    rw [hsum i]
    ring
  rw [heq]
  refine le_trans (vecNorm2_add3_le
      (fun i : Fin m => F i - ∑ j : Fin n, Ytil i j * x j)
      (fun i : Fin m => ∑ j : Fin n, (Ytil i j - Y i j) * x j)
      e_ar) ?_
  exact add_le_add (add_le_add hgemv hstor) harn

/-- A uniform componentwise bound `|e_i| ≤ B` on a vector of length `m` gives
`‖e‖₂ ≤ √m B`. -/
theorem vecNorm2_const_bound {m : ℕ} (B : ℝ) (hB : 0 ≤ B)
    (e : Fin m → ℝ) (he : ∀ i, |e i| ≤ B) :
    vecNorm2 e ≤ Real.sqrt m * B := by
  have hb : vecNorm2 e ≤ vecNorm2 (fun _ : Fin m => B) :=
    vecNorm2_le_of_abs_le e (fun _ => B) he
  have hconst : vecNorm2 (fun _ : Fin m => B) = Real.sqrt m * B := by
    unfold vecNorm2 vecNorm2Sq
    rw [show (∑ _i : Fin m, B ^ 2) = (m : ℝ) * B ^ 2 by
          simp [Finset.sum_const, Fintype.card_fin, nsmul_eq_mul]]
    rw [Real.sqrt_mul (Nat.cast_nonneg m) (B ^ 2), Real.sqrt_sq hB]
  rw [hconst] at hb
  exact hb

/-- **Residual error bound** (Lemma A.1(iv)).

If every component of the residual-kernel error `e_σ ∈ ℝ^{sb}` satisfies
`|e_σ,i| ≤ C_δ u_σ D_δ`, which is the residual-kernel bound of Assumption 5.2,
then

  `‖e_σ‖₂ ≤ √(sb) C_δ u_σ D_δ = B_σ`.

The componentwise bound is a hypothesis, as in the paper. -/
theorem residual_source_bound {sb : ℕ} (Cδ uσ Dδ : ℝ)
    (hbound : 0 ≤ Cδ * uσ * Dδ) (e : Fin sb → ℝ)
    (he : ∀ i, |e i| ≤ Cδ * uσ * Dδ) :
    vecNorm2 e ≤ Real.sqrt sb * (Cδ * uσ * Dδ) :=
  vecNorm2_const_bound (Cδ * uσ * Dδ) hbound e he

/-- **Gram matrix error bound applied to `d`** (compare Lemma A.1(ii)).

`Ghat` stands for the computed Gram matrix of the stored block applied to `d`.
Its kernel bound `hgemm` is a hypothesis of the form proved in
`matMul_apply_error_bound_vecNorm2`. The reduction error satisfies
`|e_ar| ≤ C u (|Y| |Y|ᵀ) |d|` componentwise. Then the error against the exact
`YYᵀ d` satisfies

  `‖Ghat + e_ar - YYᵀ d‖₂ ≤ γ_n ‖(|Ỹ| |Ỹ|ᵀ) |d|‖₂ + (u(2 + u) + C u) ‖(|Y| |Y|ᵀ) |d|‖₂`.

The three terms are GEMM rounding, feature storage, and the AllReduce. The
first-order coefficient `γ_n + 2u + C u` is that of `θ_G` in Eq. (8) for
`φ_G = γ_n` and `κ_AR,G = C u`. The statement differs from Lemma A.1(ii): it
concerns the full Gram matrix instead of its strict block lower triangular
part, omits the factor `α` of `q_G = α Δ_G d`, and uses one unit roundoff; see
the module docstring. -/
theorem gram_source_bound (fp : FPModel) (m n : ℕ) (C : ℝ)
    (Y Ytil : Fin m → Fin n → ℝ) (d Ghat e_ar : Fin m → ℝ) (hC : 0 ≤ C)
    (hstore : ∀ i k, |Ytil i k - Y i k| ≤ fp.u * |Y i k|)
    (hgemm : vecNorm2 (fun i : Fin m =>
          Ghat i - ∑ j : Fin m, (∑ k : Fin n, Ytil i k * Ytil j k) * d j) ≤
        gamma fp n * vecNorm2 (fun i : Fin m =>
          ∑ j : Fin m, (∑ k : Fin n, |Ytil i k| * |Ytil j k|) * |d j|))
    (har : ∀ i, |e_ar i| ≤
        C * fp.u * ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|) :
    vecNorm2 (fun i : Fin m =>
        Ghat i + e_ar i - ∑ j : Fin m, (∑ k : Fin n, Y i k * Y j k) * d j) ≤
      gamma fp n * vecNorm2 (fun i : Fin m =>
          ∑ j : Fin m, (∑ k : Fin n, |Ytil i k| * |Ytil j k|) * |d j|)
        + (fp.u * (2 + fp.u) + C * fp.u) *
            vecNorm2 (fun i : Fin m =>
              ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|) := by
  have hu : 0 ≤ fp.u := fp.u_nonneg
  have hstor := gram_storage_apply_error_vecNorm2 fp.u hu Y Ytil d hstore
  have harn := scaled_error_vecNorm2 (C * fp.u) (mul_nonneg hC hu) e_ar
      (fun i : Fin m => ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|) har
  have hsum : ∀ i : Fin m,
      (∑ j : Fin m,
          ((∑ k : Fin n, Ytil i k * Ytil j k)
            - ∑ k : Fin n, Y i k * Y j k) * d j) =
        (∑ j : Fin m, (∑ k : Fin n, Ytil i k * Ytil j k) * d j)
          - ∑ j : Fin m, (∑ k : Fin n, Y i k * Y j k) * d j := by
    intro i
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro j _; rw [sub_mul]
  have heq :
      (fun i : Fin m =>
          Ghat i + e_ar i - ∑ j : Fin m, (∑ k : Fin n, Y i k * Y j k) * d j) =
        (fun i : Fin m =>
          (Ghat i - ∑ j : Fin m, (∑ k : Fin n, Ytil i k * Ytil j k) * d j)
            + (∑ j : Fin m,
                ((∑ k : Fin n, Ytil i k * Ytil j k)
                  - ∑ k : Fin n, Y i k * Y j k) * d j) + e_ar i) := by
    funext i
    rw [hsum i]
    ring
  rw [heq]
  set g := gamma fp n
  set p := vecNorm2 (fun i : Fin m =>
    ∑ j : Fin m, (∑ k : Fin n, |Ytil i k| * |Ytil j k|) * |d j|)
  set q := vecNorm2 (fun i : Fin m =>
    ∑ j : Fin m, (∑ k : Fin n, |Y i k| * |Y j k|) * |d j|)
  clear_value g p q
  refine le_trans (vecNorm2_add3_le
      (fun i : Fin m =>
        Ghat i - ∑ j : Fin m, (∑ k : Fin n, Ytil i k * Ytil j k) * d j)
      (fun i : Fin m =>
        ∑ j : Fin m,
          ((∑ k : Fin n, Ytil i k * Ytil j k)
            - ∑ k : Fin n, Y i k * Y j k) * d j)
      e_ar) ?_
  refine le_trans (add_le_add (add_le_add hgemm hstor) harn) ?_
  apply le_of_eq
  ring

end SStep.CASGD
