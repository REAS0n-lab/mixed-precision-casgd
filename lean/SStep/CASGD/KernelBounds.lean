-- SStep/CASGD/KernelBounds.lean

import SStep.CASGD.LocalModel

/-!
# Margin, Gram matrix, and descent-direction error bounds (Lemma A.1(i), (ii), (v))

The componentwise bounds of Lemma A.1(i), (ii), and (v) are derived from the
requirements of `OuterIteration.IsComputed`, following the "Margin", "Gram
matrix", and "Descent direction" paragraphs of the proof of Lemma A.1.

## Main results

* `OuterIteration.margin_error_abs`: `|r̂ - r| ≤ θ_r |Y| |x|` (Eq. (16)).
* `OuterIteration.gram_error_abs`: `|Ĝ - G| ≤ θ_G |Y| |Y|ᵀ`, the bound on the
  full Gram matrix from which Eq. (17) follows.
* `OuterIteration.descent_error_abs`: `|ĝ - Yᵀ d̂| ≤ θ_g |Y|ᵀ |d̂|`, the
  componentwise bound in the proof of Lemma A.1(v).
* `OuterIteration.gramL_error_abs`: Eq. (17), `|Δ_G| ≤ θ_G H_L` and
  `|Ĝ_L| ≤ (1 + θ_G) H_L`.
* `OuterIteration.margin_error_norm`, `OuterIteration.gram_apply_error_norm`,
  `OuterIteration.gramL_error_opNorm2Le`: the 2-norm statements
  `‖q_r‖₂ ≤ B_r`, `‖q_G‖₂ ≤ B_G`, and `‖|Δ_G|‖₂ ≤ D_G` of Lemma A.1(i) and (ii).
* `OuterIteration.abs_G_L_apply_norm_le`, `OuterIteration.r_norm_le`,
  `OuterIteration.Ytd_norm_le`: the three facts about the source quantities of
  Eq. (7) stated before Lemma A.1.

The rank-local slabs of the block-column partition are the fibers of the rank
map `rk`; the sums over ranks are evaluated with `Finset.sum_fiberwise`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-- A stored factor `a'` with `|a' - a| ≤ u |a|` satisfies `|a'| ≤ (1 + u) |a|`. -/
private theorem stored_abs_le (u a a' : ℝ) (ha : |a' - a| ≤ u * |a|) :
    |a'| ≤ (1 + u) * |a| := by
  have := abs_sub_abs_le_abs_sub a' a
  linarith

/-- A product with one stored factor: if `|a' - a| ≤ u |a|`, then
`|a' x - a x| ≤ u |a| |x|` and `|a'| |x| ≤ (1 + u) |a| |x|`. -/
private theorem stored_mul_error (u a a' x : ℝ) (ha : |a' - a| ≤ u * |a|) :
    |a' * x - a * x| ≤ u * (|a| * |x|) ∧ |a'| * |x| ≤ (1 + u) * (|a| * |x|) := by
  constructor
  · rw [← sub_mul, abs_mul, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right ha (abs_nonneg x)
  · rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right (stored_abs_le u a a' ha) (abs_nonneg x)

/-- Storage error followed by a kernel factor on the stored operands. Let the
stored terms `a` and the exact terms `e` satisfy `|a - e| ≤ σ m` with a
majorant `m ≥ |e|`, let `A ≤ (1 + σ) m`, and let `v` satisfy the kernel bound
`|v - ∑ a| ≤ φ ∑ A` (Eq. (2)). Then

  `|v - ∑ e| ≤ [(1 + σ)(1 + φ) - 1] ∑ m`  and  `|v| ≤ (1 + σ)(1 + φ) ∑ m`. -/
private theorem stored_kernel_error {ι : Type*} (T : Finset ι) (σ φ v : ℝ) (hφ : 0 ≤ φ)
    (a A e m : ι → ℝ) (hae : ∀ k, |a k - e k| ≤ σ * m k)
    (hA : ∀ k, A k ≤ (1 + σ) * m k) (he : ∀ k, |e k| ≤ m k)
    (hker : |v - ∑ k ∈ T, a k| ≤ φ * ∑ k ∈ T, A k) :
    |v - ∑ k ∈ T, e k| ≤ ((1 + σ) * (1 + φ) - 1) * ∑ k ∈ T, m k ∧
      |v| ≤ (1 + σ) * (1 + φ) * ∑ k ∈ T, m k := by
  have h1 : |∑ k ∈ T, a k - ∑ k ∈ T, e k| ≤ σ * ∑ k ∈ T, m k := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => hae k)
  have h2 : φ * ∑ k ∈ T, A k ≤ φ * ((1 + σ) * ∑ k ∈ T, m k) := by
    rw [Finset.mul_sum (a := 1 + σ)]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => hA k) hφ
  have h3 : |∑ k ∈ T, e k| ≤ ∑ k ∈ T, m k :=
    (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => he k)
  have h4 := abs_sub_le v (∑ k ∈ T, a k) (∑ k ∈ T, e k)
  have h5 := abs_sub_abs_le_abs_sub v (∑ k ∈ T, e k)
  constructor <;> linarith

/-- Rank-local kernels followed by an AllReduce. With the terms of
`stored_kernel_error`, let rank `p` own the indices `k` with `rk k = p` and
compute `v p` with kernel factor `φ` (Eq. (2)), and let `out` satisfy the
AllReduce bound `|out - ∑_p v_p| ≤ κ ∑_p |v_p|` (Eq. (5)). Then

  `|out - ∑ e| ≤ [(1 + σ)(1 + φ)(1 + κ) - 1] ∑ m`. -/
private theorem partition_reduce_error {ι : Type*} [Fintype ι] {P : ℕ} (rk : ι → Fin P)
    (σ φ κ out : ℝ) (hφ : 0 ≤ φ) (hκ : 0 ≤ κ) (v : Fin P → ℝ) (a A e m : ι → ℝ)
    (hae : ∀ k, |a k - e k| ≤ σ * m k) (hA : ∀ k, A k ≤ (1 + σ) * m k)
    (he : ∀ k, |e k| ≤ m k)
    (hker : ∀ p, |v p - ∑ k, (if rk k = p then a k else 0)| ≤
      φ * ∑ k, (if rk k = p then A k else 0))
    (har : |out - ∑ p, v p| ≤ κ * ∑ p, |v p|) :
    |out - ∑ k, e k| ≤ ((1 + σ) * (1 + φ) * (1 + κ) - 1) * ∑ k, m k := by
  have hp := fun p => stored_kernel_error (Finset.univ.filter (rk · = p)) σ φ (v p) hφ
    a A e m hae hA he (by simpa only [Finset.sum_filter] using hker p)
  rw [← Finset.sum_fiberwise Finset.univ rk e, ← Finset.sum_fiberwise Finset.univ rk m]
  have h1 : |∑ p, v p - ∑ p, ∑ k ∈ Finset.univ.filter (rk · = p), e k| ≤
      ((1 + σ) * (1 + φ) - 1) * ∑ p, ∑ k ∈ Finset.univ.filter (rk · = p), m k := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun p _ => (hp p).1)
  have h2 : κ * ∑ p, |v p| ≤
      κ * ((1 + σ) * (1 + φ) * ∑ p, ∑ k ∈ Finset.univ.filter (rk · = p), m k) := by
    rw [Finset.mul_sum (a := (1 + σ) * (1 + φ))]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun p _ => (hp p).2) hκ
  have h3 := abs_sub_le out (∑ p, v p) (∑ p, ∑ k ∈ Finset.univ.filter (rk · = p), e k)
  linarith

/-- An entrywise majorant `|E| ≤ c B` with `c ≥ 0` gives
`‖E x‖₂ ≤ c ‖B |x|‖₂`. -/
private theorem scaled_apply_norm_le {m p : ℕ} (c : ℝ) (hc : 0 ≤ c)
    (E B : Fin m → Fin p → ℝ) (x : Fin p → ℝ) (hE : ∀ i j, |E i j| ≤ c * B i j) :
    vecNorm2 (fun i => ∑ j, E i j * x j) ≤ c * vecNorm2 (fun i => ∑ j, B i j * |x j|) :=
  scaled_error_vecNorm2 c hc _ _ fun i => by
    rw [Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right (hE i j) (abs_nonneg _)

/-- `θ_G ≥ 0` for nonnegative coefficients. -/
private theorem KernelParams.θG_nonneg (R : KernelParams) (hR : R.Nonneg) : 0 ≤ R.θG :=
  sub_nonneg.2 (one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le
    (one_le_pow₀ (by linarith [hR.uA])) (by linarith [hR.φG])) (by linarith [hR.κG]))

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

/-! ## Componentwise bounds -/

/-- **Margin error** (Lemma A.1(i), Eq. (16)): `|r̂ - r| ≤ θ_r |Y| |x|`
componentwise, with `θ_r = (1 + u_A)(1 + φ_r)(1 + κ_{AR,r}) - 1` of Eq. (8).
Derived from the storage, margin-kernel, and margin-AllReduce requirements of
`IsComputed`. -/
theorem margin_error_abs (R : KernelParams) (zmax : ℝ) (hR : R.Nonneg)
    (hcomp : D.IsComputed R zmax) :
    ∀ i, |D.rhat i - D.r i| ≤ R.θr * ∑ k : Fin n, |D.Y i k| * |D.x k| := fun i =>
  partition_reduce_error D.rk R.uA R.φr R.κr (D.rhat i) hR.φr hR.κr (fun p => D.v p i)
    (fun k => D.Yt i k * D.x k) (fun k => |D.Yt i k| * |D.x k|) (fun k => D.Y i k * D.x k)
    (fun k => |D.Y i k| * |D.x k|)
    (fun k => (stored_mul_error R.uA _ _ (D.x k) (hcomp.storage i k)).1)
    (fun k => (stored_mul_error R.uA _ _ (D.x k) (hcomp.storage i k)).2)
    (fun _ => (abs_mul _ _).le) (fun p => hcomp.marginKernel p i) (hcomp.marginAllReduce i)

/-- **Gram matrix error** (proof of Lemma A.1(ii)): `|Ĝ - G| ≤ θ_G |Y| |Y|ᵀ`
entrywise, with `θ_G = (1 + u_A)²(1 + φ_G)(1 + κ_{AR,G}) - 1` of Eq. (8).
Derived from the storage, Gram-kernel, and Gram-AllReduce requirements of
`IsComputed`. Eq. (17) is its restriction to the strict block lower triangular
part (`gramL_error_abs`). -/
theorem gram_error_abs (R : KernelParams) (zmax : ℝ) (hR : R.Nonneg)
    (hcomp : D.IsComputed R zmax) :
    ∀ i j, |D.Ghat i j - D.G i j| ≤ R.θG * D.H i j := by
  intro i j
  have hA : ∀ k, |D.Yt i k| * |D.Yt j k| ≤
      (1 + R.uA * (2 + R.uA)) * (|D.Y i k| * |D.Y j k|) := fun k =>
    (mul_le_mul (stored_abs_le R.uA _ _ (hcomp.storage i k))
      (stored_abs_le R.uA _ _ (hcomp.storage j k)) (abs_nonneg _)
      (mul_nonneg (by linarith [hR.uA]) (abs_nonneg _))).trans_eq (by ring)
  rw [show R.θG = (1 + R.uA * (2 + R.uA)) * (1 + R.φG) * (1 + R.κG) - 1 by
    unfold KernelParams.θG; ring]
  exact partition_reduce_error D.rk (R.uA * (2 + R.uA)) R.φG R.κG (D.Ghat i j) hR.φG hR.κG
    (fun p => D.W p i j) (fun k => D.Yt i k * D.Yt j k) _ (fun k => D.Y i k * D.Y j k)
    (fun k => |D.Y i k| * |D.Y j k|)
    (fun k => mul_storage_error R.uA _ _ _ _ hR.uA (hcomp.storage i k) (hcomp.storage j k))
    hA (fun _ => (abs_mul _ _).le) (fun p => hcomp.gramKernel p i j) (hcomp.gramAllReduce i j)

/-- **Descent-direction error** (proof of Lemma A.1(v)):
`|ĝ - Yᵀ d̂| ≤ θ_g |Y|ᵀ |d̂|` componentwise, with
`θ_g = (1 + u_A)(1 + φ_g) - 1` of Eq. (8). Derived from the storage and
descent-kernel requirements of `IsComputed`. -/
theorem descent_error_abs (R : KernelParams) (zmax : ℝ) (hR : R.Nonneg)
    (hcomp : D.IsComputed R zmax) :
    ∀ k, |D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i| ≤
      R.θg * ∑ i : Fin (s * b), |D.Y i k| * |D.dhat i| := fun k =>
  (stored_kernel_error Finset.univ R.uA R.φg (D.ghat k) hR.φg
    (fun i => D.Yt i k * D.dhat i) (fun i => |D.Yt i k| * |D.dhat i|)
    (fun i => D.Y i k * D.dhat i) (fun i => |D.Y i k| * |D.dhat i|)
    (fun i => (stored_mul_error R.uA _ _ (D.dhat i) (hcomp.storage i k)).1)
    (fun i => (stored_mul_error R.uA _ _ (D.dhat i) (hcomp.storage i k)).2)
    (fun _ => (abs_mul _ _).le) (hcomp.descentKernel k)).1

/-! ## The strict block lower triangular part -/

/-- `|G_L| ≤ H_L` entrywise (Appendix A.1). -/
private theorem abs_G_L_le (i j : Fin (s * b)) : |D.G_L i j| ≤ D.H_L i j :=
  strictBlockLower_abs_le_mask b D.G D.H i j
    ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun _ _ => (abs_mul _ _).le))

/-- **Eq. (17)**: `|Δ_G| ≤ θ_G H_L` and `|Ĝ_L| ≤ (1 + θ_G) H_L` entrywise, where
`Δ_G = Ĝ_L - G_L`. The bound `|Ĝ - G| ≤ θ_G |Y| |Y|ᵀ` on the full Gram matrix
is the hypothesis `hii`; `gram_error_abs` derives it from `IsComputed`. -/
theorem gramL_error_abs (R : KernelParams)
    (hii : ∀ i j, |D.Ghat i j - D.G i j| ≤ R.θG * D.H i j) :
    ∀ i j, |D.Ghat_L i j - D.G_L i j| ≤ R.θG * D.H_L i j ∧
      |D.Ghat_L i j| ≤ (1 + R.θG) * D.H_L i j := by
  intro i j
  have hΔ : |D.Ghat_L i j - D.G_L i j| ≤ R.θG * D.H_L i j := by
    unfold Ghat_L G_L H_L strictBlockLower
    split_ifs
    · exact hii i j
    · simp
  have h1 := abs_sub_abs_le_abs_sub (D.Ghat_L i j) (D.G_L i j)
  have h2 := D.abs_G_L_le i j
  exact ⟨hΔ, by linarith⟩

/-! ## 2-norm statements of Lemma A.1(i) and (ii) -/

/-- **Lemma A.1(i)**: `‖q_r‖₂ = ‖r̂ - r‖₂ ≤ θ_r T_r = B_r` (Eq. (9)). The
right-hand side is `(D.budget R Ks nH nY βY).Br` by definition. -/
theorem margin_error_norm (R : KernelParams) (zmax : ℝ) (hR : R.Nonneg)
    (hcomp : D.IsComputed R zmax) :
    vecNorm2 (fun i => D.rhat i - D.r i) ≤ R.θr * D.Tr :=
  scaled_error_vecNorm2 R.θr
    (sub_nonneg.2 (one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le
      (by linarith [hR.uA]) (by linarith [hR.φr])) (by linarith [hR.κr])))
    _ _ (D.margin_error_abs R zmax hR hcomp)

/-- **Lemma A.1(ii), first part**: `‖q_G‖₂ = ‖α Δ_G d‖₂ ≤ α θ_G T_G = B_G`
(Eq. (9)), for `α ≥ 0`. The right-hand side is `(D.budget R Ks nH nY βY).BG` by
definition. -/
theorem gram_apply_error_norm (R : KernelParams) (zmax : ℝ) (hR : R.Nonneg)
    (hα : 0 ≤ D.α) (hcomp : D.IsComputed R zmax) :
    vecNorm2 (fun i => D.α * ∑ j : Fin (s * b), (D.Ghat_L i j - D.G_L i j) * D.d j) ≤
      D.α * R.θG * D.TG := by
  rw [vecNorm2_smul, abs_of_nonneg hα, mul_assoc]
  exact mul_le_mul_of_nonneg_left (scaled_apply_norm_le R.θG (R.θG_nonneg hR) _ D.H_L D.d
    fun i j => (D.gramL_error_abs R (D.gram_error_abs R zmax hR hcomp) i j).1) hα

/-- **Lemma A.1(ii), second part**: `‖|Δ_G|‖₂ ≤ θ_G ‖H_L‖₂ = D_G` (Eq. (9)), in
the form: every bound `nH` on the operator 2-norm of `H_L` gives the bound
`θ_G nH` on that of `|Δ_G|`. With `nH` the argument of `D.budget`, `θ_G nH` is
`(D.budget R Ks nH nY βY).DG` by definition. -/
theorem gramL_error_opNorm2Le (R : KernelParams) (zmax nH : ℝ) (hR : R.Nonneg)
    (hcomp : D.IsComputed R zmax) (hH : opNorm2Le D.H_L nH) :
    opNorm2Le (fun i j => |D.Ghat_L i j - D.G_L i j|) (R.θG * nH) := by
  intro x
  have hθ := R.θG_nonneg hR
  have h1 := scaled_apply_norm_le R.θG hθ (fun i j => |D.Ghat_L i j - D.G_L i j|) D.H_L x
    fun i j => (abs_abs _).trans_le
      (D.gramL_error_abs R (D.gram_error_abs R zmax hR hcomp) i j).1
  have h2 := hH (fun j => |x j|)
  rw [vecNorm2_abs] at h2
  exact h1.trans ((mul_le_mul_of_nonneg_left h2 hθ).trans_eq (mul_assoc _ _ _).symm)

/-! ## The source quantities of Eq. (7) -/

/-- `‖|G_L| |d|‖₂ ≤ ‖H_L |d|‖₂ = T_G` (Appendix A.1, Eq. (7)). -/
theorem abs_G_L_apply_norm_le :
    vecNorm2 (fun i => ∑ j : Fin (s * b), |D.G_L i j| * |D.d j|) ≤ D.TG :=
  vecNorm2_le_of_abs_le _ _ fun i => by
    rw [abs_of_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (abs_nonneg _) (abs_nonneg _))]
    exact Finset.sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_right (D.abs_G_L_le i j) (abs_nonneg _)

/-- `‖r‖₂ ≤ ‖|Y| |x|‖₂ = T_r` (Appendix A.1, Eq. (7)). -/
theorem r_norm_le : vecNorm2 D.r ≤ D.Tr :=
  applyVec_vecNorm2_le_of_entry_le D.Y (fun i k => |D.Y i k|) D.x fun _ _ => le_rfl

/-- `‖Yᵀ d‖₂ ≤ ‖|Y|ᵀ |d|‖₂ = T_g` (Appendix A.1, Eq. (7)). -/
theorem Ytd_norm_le : vecNorm2 D.Ytd ≤ D.Tg :=
  applyVec_vecNorm2_le_of_entry_le (fun k i => D.Y i k) (fun k i => |D.Y i k|) D.d
    fun _ _ => le_rfl

end OuterIteration

end SStep.CASGD
