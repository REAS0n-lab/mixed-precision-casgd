-- SStep/CASGD/LocalTheorem.lean

import SStep.CASGD.LocalModel

/-!
# Feedback and assembly in the proof of Theorem 5.6

This module proves the part of Theorem 5.6 that follows Lemma A.1 and Remark A.2
in Appendix A.1, for the model of one outer iteration in `LocalModel.lean`.

* `strictBlockLower_neumann_resolution_of_le`: a componentwise inequality
  `u ≤ v + L u` with `L` nonnegative and strict block lower triangular implies
  `u ≤ S_{s-1} v`, where `S_{s-1} = ∑_{k<s} L^k`. This is the multiplication of
  Eq. (20) by the nonnegative inverse `(I - N)⁻¹`.
* `strictBlockLower_neumannSum_inverse`: `S_{s-1}` is the two-sided inverse of
  `I - L`, so `neumannSum (s * b) (D.Nmat Lσ) (s - 1)` is `(I - L_σ α |G_L|)⁻¹`
  of Eq. (6).
* `strictBlockLower_feedback_norm_le`: the passage from Eq. (20) to 2-norms.
* `OuterIteration.Nmat_apply`: the entries of `D.Nmat Lσ` are
  `L_σ α |G_L|`, the matrix `N` of Eq. (20).
* `OuterIteration.residual_kernel_error_norm_le`: Lemma A.1(iv).
* `OuterIteration.residual_history_recursion`: the recursion Eq. (20).
* `OuterIteration.residual_history_error_le`: Eq. (21),
  `‖ε‖₂ ≤ K_s Q / (1 - τ)`.
* `OuterIteration.descent_error_norm_le`: the 2-norm bound of Lemma A.1(v).
* `OuterIteration.update_error_norm_le`: Lemma A.1(vi).
* `OuterIteration.local_error_of_kernel_bounds`: Eq. (21) and Eq. (11),
  `‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ ρ_block`, by the decomposition Eq. (22).

The entrywise conclusions of Lemma A.1(i), (ii), (iii), and (v) and the bound
`‖q_c^ex‖₂ ≤ B_c` are hypotheses of the theorems of this module. The scalars
`Ks`, `nH`, `nY`, and `βY` are upper bounds on `K_s`, `‖H_L‖₂`, `‖Y‖₂`, and
`β_Y` in the sense of `opNorm2Le` and `rectOpNorm2Le`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## The finite Neumann sum as a nonnegative inverse -/

/-- The strict block lower triangular part of an entrywise nonnegative matrix
is entrywise nonnegative. -/
private theorem strictBlockLower_nonneg (b : ℕ) {N : ℕ} (M : Fin N → Fin N → ℝ)
    (hM : ∀ i j, 0 ≤ M i j) (i j : Fin N) : 0 ≤ strictBlockLower b M i j := by
  by_cases h : (j : ℕ) / b < (i : ℕ) / b
  · simpa [strictBlockLower, h] using hM i j
  · simp [strictBlockLower, h]

/-- **Resolution of a componentwise inequality by the finite Neumann sum.**

Let `L = strictBlockLower b M` with `M ≥ 0` entrywise and
`S_{s-1} = ∑_{k<s} L^k`. If `u ≤ v + L u` componentwise, then

  `u_i ≤ ∑_j S_{s-1}(i, j) v_j`.

No sign condition on `u` or `v` is required. In the proof of Theorem 5.6 this
is the step from Eq. (20) to `|ε| ≤ (I - N)⁻¹ (w + Π |ε|)`, with `u = |ε|`,
`L = N`, and `v = w + Π |ε|`. The proof iterates the inequality: for every `k`,
`u ≤ S_k v + L^{k+1} u`, and `L^s = 0`. -/
theorem strictBlockLower_neumann_resolution_of_le (s b : ℕ) (hs : 0 < s)
    (M : Fin (s * b) → Fin (s * b) → ℝ) (hM : ∀ i j, 0 ≤ M i j)
    (u v : Fin (s * b) → ℝ)
    (hle : ∀ i, u i ≤ v i + ∑ j : Fin (s * b), strictBlockLower b M i j * u j) :
    ∀ i, u i ≤
      ∑ j : Fin (s * b), neumannSum (s * b) (strictBlockLower b M) (s - 1) i j * v j := by
  have hL := strictBlockLower_nonneg b M hM
  have key : ∀ k i, u i ≤
      ∑ j : Fin (s * b), neumannSum (s * b) (strictBlockLower b M) k i j * v j
        + ∑ j : Fin (s * b), matPow (s * b) (strictBlockLower b M) (k + 1) i j * u j := by
    intro k
    induction k with
    | zero =>
        intro i
        simpa [neumannSum_zero, matPow_one, idMatrix] using hle i
    | succ k ih =>
        intro i
        have hstep :
            ∑ j : Fin (s * b), matPow (s * b) (strictBlockLower b M) (k + 1) i j * u j ≤
              ∑ j : Fin (s * b), matPow (s * b) (strictBlockLower b M) (k + 1) i j * v j
                + ∑ j : Fin (s * b),
                    matPow (s * b) (strictBlockLower b M) (k + 1 + 1) i j * u j := by
          calc
            ∑ j : Fin (s * b), matPow (s * b) (strictBlockLower b M) (k + 1) i j * u j
                ≤ ∑ j : Fin (s * b), matPow (s * b) (strictBlockLower b M) (k + 1) i j
                    * (v j + ∑ l : Fin (s * b), strictBlockLower b M j l * u l) :=
                  Finset.sum_le_sum fun j _ =>
                    mul_le_mul_of_nonneg_left (hle j) (matPow_nonneg _ _ hL (k + 1) i j)
            _ = _ := by
                  rw [matPow_succ_right (s * b) _ (k + 1)]
                  simp only [matMul, mul_add, Finset.sum_add_distrib, Finset.mul_sum,
                    Finset.sum_mul]
                  rw [Finset.sum_comm]
                  simp only [mul_assoc]
        have hi := ih i
        simp only [neumannSum_succ, add_mul, Finset.sum_add_distrib]
        linarith
  intro i
  have h := key (s - 1) i
  rw [Nat.sub_add_cancel hs, matPow_strictBlockLower_eq_zero s b M] at h
  simpa using h

/-- **The finite Neumann sum inverts `I - L`.**

For `L = strictBlockLower b M` over `Fin (s * b)` and `S_{s-1} = ∑_{k<s} L^k`,

  `(I - L) S_{s-1} = I` and `S_{s-1} (I - L) = I`.

With `M = L_σ α |G|` this identifies `neumannSum (s * b) (D.Nmat Lσ) (s - 1)`
with `(I - L_σ α |G_L|)⁻¹` in the definition of `K_s`, Eq. (6). -/
theorem strictBlockLower_neumannSum_inverse (s b : ℕ) (hs : 0 < s)
    (M : Fin (s * b) → Fin (s * b) → ℝ) :
    matMul (s * b) (fun i j => idMatrix (s * b) i j - strictBlockLower b M i j)
        (neumannSum (s * b) (strictBlockLower b M) (s - 1)) = idMatrix (s * b) ∧
      matMul (s * b) (neumannSum (s * b) (strictBlockLower b M) (s - 1))
        (fun i j => idMatrix (s * b) i j - strictBlockLower b M i j) = idMatrix (s * b) := by
  have hl := neumann_telescope (s * b) (strictBlockLower b M) (s - 1)
  have hr := neumann_telescope_right (s * b) (strictBlockLower b M) (s - 1)
  rw [Nat.sub_add_cancel hs, matPow_strictBlockLower_eq_zero s b M] at hl hr
  simp only [sub_zero] at hl hr
  exact ⟨hl, hr⟩

/-- **Passage from the recursion Eq. (20) to 2-norms.**

Let `L = strictBlockLower b M` with `M ≥ 0` entrywise, let `Ks` bound the
operator 2-norm of `S_{s-1} = ∑_{k<s} L^k`, let `nH` bound the operator 2-norm
of `H`, and let `c ≥ 0`. If `|u| ≤ w + L |u| + c H |u|` componentwise, then

  `‖u‖₂ ≤ Ks (‖w‖₂ + c nH ‖u‖₂)`.

In the proof of Theorem 5.6, `u = ε`, `L = N`, `H = H_L`, and `c H_L`
majorizes `Π` of Eq. (20), so that the right-hand side is at most
`K_s Q + τ ‖ε‖₂`. -/
theorem strictBlockLower_feedback_norm_le (s b : ℕ) (hs : 0 < s)
    (M H : Fin (s * b) → Fin (s * b) → ℝ) (hM : ∀ i j, 0 ≤ M i j)
    (u w : Fin (s * b) → ℝ) (c Ks nH : ℝ) (hc : 0 ≤ c) (hKs0 : 0 ≤ Ks)
    (hKs : opNorm2Le (neumannSum (s * b) (strictBlockLower b M) (s - 1)) Ks)
    (hH : opNorm2Le H nH)
    (hrec : ∀ i, |u i| ≤
      w i + ∑ j : Fin (s * b), strictBlockLower b M i j * |u j|
        + c * ∑ j : Fin (s * b), H i j * |u j|) :
    vecNorm2 u ≤ Ks * (vecNorm2 w + c * (nH * vecNorm2 u)) := by
  have hres := strictBlockLower_neumann_resolution_of_le s b hs M hM (fun i => |u i|)
    (fun i => w i + c * matMulVec (s * b) H (fun j => |u j|) i)
    (fun i => by have := hrec i; simp only [matMulVec]; linarith)
  have hHu := hH (fun j => |u j|)
  rw [vecNorm2_abs] at hHu
  calc
    vecNorm2 u
        ≤ vecNorm2 (matMulVec (s * b) (neumannSum (s * b) (strictBlockLower b M) (s - 1))
            (fun i => w i + c * matMulVec (s * b) H (fun j => |u j|) i)) :=
          vecNorm2_le_of_abs_le _ _ hres
    _ ≤ Ks * vecNorm2 (fun i => w i + c * matMulVec (s * b) H (fun j => |u j|) i) := hKs _
    _ ≤ Ks * (vecNorm2 w + c * (nH * vecNorm2 u)) := by
          refine mul_le_mul_of_nonneg_left ((vecNorm2_add_le w _).trans ?_) hKs0
          rw [vecNorm2_smul, abs_of_nonneg hc]
          exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hHu hc)

/-- If `|e_j| ≤ c h_j` for all `j`, then `|∑_j e_j x_j| ≤ c ∑_j h_j |x_j|`. -/
private theorem abs_sum_mul_le {m : ℕ} (e h x : Fin m → ℝ) (c : ℝ)
    (he : ∀ j, |e j| ≤ c * h j) :
    |∑ j : Fin m, e j * x j| ≤ c * ∑ j : Fin m, h j * |x j| := by
  calc
    |∑ j : Fin m, e j * x j| ≤ ∑ j : Fin m, |e j * x j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j : Fin m, c * (h j * |x j|) := Finset.sum_le_sum fun j _ => by
          rw [abs_mul, ← mul_assoc]
          exact mul_le_mul_of_nonneg_right (he j) (abs_nonneg _)
    _ = c * ∑ j : Fin m, h j * |x j| := by rw [Finset.mul_sum]

namespace KernelParams.Nonneg

variable {R : KernelParams} (hR : R.Nonneg)
include hR

/-- `θ_r ≥ 0` (Eq. (8)) for nonnegative coefficients. -/
private theorem θr_nonneg : 0 ≤ R.θr := by
  have h : 1 ≤ (1 + R.uA) * (1 + R.φr) * (1 + R.κr) :=
    one_le_mul_of_one_le_of_one_le
      (one_le_mul_of_one_le_of_one_le (by linarith [hR.uA]) (by linarith [hR.φr]))
      (by linarith [hR.κr])
  unfold KernelParams.θr
  linarith

/-- `θ_G ≥ 0` (Eq. (8)) for nonnegative coefficients. -/
private theorem θG_nonneg : 0 ≤ R.θG := by
  have h : 1 ≤ (1 + R.uA) ^ 2 * (1 + R.φG) * (1 + R.κG) :=
    one_le_mul_of_one_le_of_one_le
      (one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith [hR.uA]))
        (by linarith [hR.φG]))
      (by linarith [hR.κG])
  unfold KernelParams.θG
  linarith

/-- `θ_g ≥ 0` (Eq. (8)) for nonnegative coefficients. -/
private theorem θg_nonneg : 0 ≤ R.θg := by
  have h : 1 ≤ (1 + R.uA) * (1 + R.φg) :=
    one_le_mul_of_one_le_of_one_le (by linarith [hR.uA]) (by linarith [hR.φg])
  unfold KernelParams.θg
  linarith

/-- `ψ_c ≥ 0` (Eq. (8)) for nonnegative coefficients. -/
private theorem ψc_nonneg (s b : ℕ) : 0 ≤ R.ψc s b :=
  add_nonneg hR.aG (mul_nonneg hR.ac (Nat.cast_nonneg _))

end KernelParams.Nonneg

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

/-- The entries of `D.Nmat Lσ` are `L_σ α |G_L|`: `D.Nmat Lσ` is the matrix `N`
of Eq. (20), and `neumannSum (s * b) (D.Nmat Lσ) (s - 1)` is `(I - N)⁻¹` of
Eq. (6) by `strictBlockLower_neumannSum_inverse`. -/
theorem Nmat_apply (Lσ : ℝ) (i j : Fin (s * b)) :
    D.Nmat Lσ i j = Lσ * D.α * |D.G_L i j| := by
  by_cases h : (j : ℕ) / b < (i : ℕ) / b <;> simp [Nmat, G_L, strictBlockLower, h]

/-- `Yᵀ d̂ = Yᵀ d + Yᵀ ε` componentwise. -/
private theorem Yt_dhat_eq (k : Fin n) :
    ∑ i : Fin (s * b), D.Y i k * D.dhat i
      = D.Ytd k + rectMatMulVec (finiteTranspose D.Y) D.ε k := by
  simp only [Ytd, rectMatMulVec, finiteTranspose, ε, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-! ## Lemma A.1(iv) and the feedback step -/

/-- **Residual kernel error** (Lemma A.1(iv)).

With `e_σ := d̂ - δ(ẑ, y_I)`, the residual-kernel requirement
`IsComputed.residualKernel` and `|ẑ| ≤ z_max` give `|e_σ| ≤ C_δ u_σ D_δ`
componentwise, hence

  `‖e_σ‖₂ ≤ C_δ u_σ D_δ √(sb) = B_σ` (Eq. (9)). -/
theorem residual_kernel_error_norm_le (R : KernelParams) (zmax Ks nH nY βY : ℝ)
    (hR : R.Nonneg) (hcomp : D.IsComputed R zmax) (hz : ∀ i, |D.zhat i| ≤ zmax) :
    vecNorm2 (fun i => D.dhat i - D.δ (D.zhat i) (D.y i)) ≤
      (D.budget R Ks nH nY βY).Bσ := by
  refine le_of_le_of_eq
    (vecNorm2_le_sqrt_card_mul_of_abs_le (fun i => D.dhat i - D.δ (D.zhat i) (D.y i))
      (mul_nonneg (mul_nonneg hR.Cδ hR.uσ) hR.Dδ)
      (fun i => hcomp.residualKernel i (hz i))) ?_
  show _ = R.Cδ * R.uσ * R.Dδ * Real.sqrt ((s * b : ℕ) : ℝ)
  ring

/-- **The recursion Eq. (20).**

Let `q_r = r̂ - r` and `e_σ = d̂ - δ(ẑ, y_I)`. Subtracting the exact inner loop
`IsExact` from the computed one gives
`ẑ - z = q_r + α Δ_G d + α G_L ε + α Δ_G ε + q_c`, and the Lipschitz property of
Assumption 5.2 gives `|ε| ≤ L_σ |ẑ - z| + |e_σ|`. With `|Δ_G| ≤ θ_G H_L` and the
bound on `q_c` of Lemma A.1(iii),

  `|ε| ≤ w + N |ε| + L_σ α (θ_G + ψ_c (1 + θ_G)) H_L |ε|`,
  `w = L_σ (|q_r| + α θ_G H_L |d| + q_c^ex) + |e_σ|`,

componentwise, with `N = L_σ α |G_L|`. The vector `α θ_G H_L |d|` majorizes
`|q_G|` and the matrix `L_σ α (θ_G + ψ_c (1 + θ_G)) H_L` majorizes `Π` of
Eq. (20). The entrywise bound `hii` of Lemma A.1(ii) on `Ĝ - G`, the Lipschitz
property `hLip`, and the correction bound `hiii` of Lemma A.1(iii) are
hypotheses. -/
theorem residual_history_recursion (R : KernelParams) (hR : R.Nonneg) (hα : 0 ≤ D.α)
    (hLip : ∀ (i : Fin (s * b)) (r r' : ℝ),
      |D.δ r (D.y i) - D.δ r' (D.y i)| ≤ R.Lσ * |r - r'|)
    (hex : D.IsExact)
    (hii : ∀ i j, |D.Ghat i j - D.G i j| ≤ R.θG * D.H i j)
    (hiii : ∀ i,
      |D.zhat i - D.rhat i - D.α * ∑ j : Fin (s * b), D.Ghat_L i j * D.dhat j| ≤
        D.qcEx R i
          + D.α * R.ψc s b * (1 + R.θG) * ∑ j : Fin (s * b), D.H_L i j * |D.ε j|) :
    ∀ i, |D.ε i| ≤
      (R.Lσ * (|D.rhat i - D.r i|
            + D.α * R.θG * (∑ j : Fin (s * b), D.H_L i j * |D.d j|) + D.qcEx R i)
          + |D.dhat i - D.δ (D.zhat i) (D.y i)|)
        + ∑ j : Fin (s * b), D.Nmat R.Lσ i j * |D.ε j|
        + R.Lσ * D.α * (R.θG + R.ψc s b * (1 + R.θG))
            * ∑ j : Fin (s * b), D.H_L i j * |D.ε j| := by
  intro i
  have hΔ : ∀ j, |D.Ghat_L i j - D.G_L i j| ≤ R.θG * D.H_L i j := by
    intro j
    by_cases h : (j : ℕ) / b < (i : ℕ) / b
    · simpa [Ghat_L, G_L, H_L, strictBlockLower, h] using hii i j
    · simp [Ghat_L, G_L, H_L, strictBlockLower, h]
  have hSd := abs_sum_mul_le (fun j => D.Ghat_L i j - D.G_L i j) (D.H_L i) D.d R.θG hΔ
  have hSε := abs_sum_mul_le (fun j => D.Ghat_L i j - D.G_L i j) (D.H_L i) D.ε R.θG hΔ
  have hSg := abs_sum_mul_le (D.G_L i) (fun j => |D.G_L i j|) D.ε 1
    (fun j => (one_mul _).ge)
  have hN : ∑ j : Fin (s * b), D.Nmat R.Lσ i j * |D.ε j|
      = R.Lσ * D.α * ∑ j : Fin (s * b), |D.G_L i j| * |D.ε j| := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [D.Nmat_apply]; ring
  have hzz : D.zhat i - D.z i
      = (D.rhat i - D.r i)
        + (D.zhat i - D.rhat i - D.α * ∑ j : Fin (s * b), D.Ghat_L i j * D.dhat j)
        + D.α * (∑ j : Fin (s * b), (D.Ghat_L i j - D.G_L i j) * D.d j)
        + D.α * (∑ j : Fin (s * b), D.G_L i j * D.ε j)
        + D.α * (∑ j : Fin (s * b), (D.Ghat_L i j - D.G_L i j) * D.ε j) := by
    have hsplit : ∑ j : Fin (s * b), D.Ghat_L i j * D.dhat j
        = ∑ j : Fin (s * b), D.G_L i j * D.d j
          + ∑ j : Fin (s * b), (D.Ghat_L i j - D.G_L i j) * D.d j
          + ∑ j : Fin (s * b), D.G_L i j * D.ε j
          + ∑ j : Fin (s * b), (D.Ghat_L i j - D.G_L i j) * D.ε j := by
      simp only [ε, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hex.margin i, hsplit]
    ring
  have hε : D.ε i = (D.dhat i - D.δ (D.zhat i) (D.y i))
      + (D.δ (D.zhat i) (D.y i) - D.δ (D.z i) (D.y i)) := by
    show D.dhat i - D.d i = _
    rw [hex.residual i]
    ring
  have hz : |D.zhat i - D.z i| ≤
      |D.rhat i - D.r i|
        + (D.qcEx R i
            + D.α * R.ψc s b * (1 + R.θG) * ∑ j : Fin (s * b), D.H_L i j * |D.ε j|)
        + D.α * (R.θG * ∑ j : Fin (s * b), D.H_L i j * |D.d j|)
        + D.α * (1 * ∑ j : Fin (s * b), |D.G_L i j| * |D.ε j|)
        + D.α * (R.θG * ∑ j : Fin (s * b), D.H_L i j * |D.ε j|) := by
    rw [hzz]
    refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add
      ((abs_add_three _ _ _).trans (add_le_add (add_le_add le_rfl (hiii i)) ?_)) ?_)) ?_)
    all_goals rw [abs_mul, abs_of_nonneg hα]
    · exact mul_le_mul_of_nonneg_left hSd hα
    · exact mul_le_mul_of_nonneg_left hSg hα
    · exact mul_le_mul_of_nonneg_left hSε hα
  calc
    |D.ε i| ≤ |D.dhat i - D.δ (D.zhat i) (D.y i)| + R.Lσ * |D.zhat i - D.z i| := by
          rw [hε]
          exact (abs_add_le _ _).trans (add_le_add le_rfl (hLip _ _ _))
    _ ≤ |D.dhat i - D.δ (D.zhat i) (D.y i)| + R.Lσ * _ :=
          add_le_add le_rfl (mul_le_mul_of_nonneg_left hz hR.Lσ)
    _ = _ := by rw [hN]; ring

/-- **Bound on the residual-history error** (Eq. (21)).

  `‖ε‖₂ ≤ K_s Q / (1 - τ)`,

with `Q` and `τ` of Eq. (10). The recursion Eq. (20) is resolved by
`strictBlockLower_feedback_norm_le`, the vector `w` satisfies
`‖w‖₂ ≤ L_σ (θ_r T_r + α θ_G T_G + B_c) + B_σ = Q` by Lemma A.1(i) to (iv), and
`‖H_L |ε|‖₂ ≤ nH ‖ε‖₂`, so that `‖ε‖₂ ≤ Ks Q + τ ‖ε‖₂`. The entrywise bounds
`hi`, `hii`, `hiii` of Lemma A.1(i) to (iii), the bound `hBc` on `‖q_c^ex‖₂`,
the Lipschitz property `hLip`, the operator-norm bounds `hKs` and `hH`, and
`τ < 1` are hypotheses. -/
theorem residual_history_error_le (R : KernelParams) (zmax Ks nH nY βY : ℝ)
    (hs : 0 < s) (hR : R.Nonneg) (hα : 0 ≤ D.α)
    (hLip : ∀ (i : Fin (s * b)) (r r' : ℝ),
      |D.δ r (D.y i) - D.δ r' (D.y i)| ≤ R.Lσ * |r - r'|)
    (hex : D.IsExact) (hcomp : D.IsComputed R zmax)
    (hz : ∀ i, |D.zhat i| ≤ zmax)
    (hKs0 : 0 ≤ Ks)
    (hKs : opNorm2Le (neumannSum (s * b) (D.Nmat R.Lσ) (s - 1)) Ks)
    (hH : opNorm2Le D.H_L nH)
    (hi : ∀ i, |D.rhat i - D.r i| ≤ R.θr * ∑ k : Fin n, |D.Y i k| * |D.x k|)
    (hii : ∀ i j, |D.Ghat i j - D.G i j| ≤ R.θG * D.H i j)
    (hiii : ∀ i,
      |D.zhat i - D.rhat i - D.α * ∑ j : Fin (s * b), D.Ghat_L i j * D.dhat j| ≤
        D.qcEx R i
          + D.α * R.ψc s b * (1 + R.θG) * ∑ j : Fin (s * b), D.H_L i j * |D.ε j|)
    (hBc : vecNorm2 (D.qcEx R) ≤ (D.budget R Ks nH nY βY).Bc)
    (hτ : (D.budget R Ks nH nY βY).τ < 1) :
    vecNorm2 D.ε ≤ (D.budget R Ks nH nY βY).epsBound := by
  have hθG := hR.θG_nonneg
  have hc : 0 ≤ R.Lσ * D.α * (R.θG + R.ψc s b * (1 + R.θG)) :=
    mul_nonneg (mul_nonneg hR.Lσ hα)
      (add_nonneg hθG (mul_nonneg (hR.ψc_nonneg s b) (by linarith)))
  have hfb := strictBlockLower_feedback_norm_le s b hs (fun i j => R.Lσ * D.α * |D.G i j|)
    D.H_L (fun i j => mul_nonneg (mul_nonneg hR.Lσ hα) (abs_nonneg _)) D.ε _ _ Ks nH
    hc hKs0 hKs hH (D.residual_history_recursion R hR hα hLip hex hii hiii)
  have hqr : vecNorm2 (fun i => D.rhat i - D.r i) ≤ R.θr * D.Tr :=
    scaled_error_vecNorm2 R.θr hR.θr_nonneg _ _ hi
  have hσ := D.residual_kernel_error_norm_le R zmax Ks nH nY βY hR hcomp hz
  have hαθ : 0 ≤ D.α * R.θG := mul_nonneg hα hθG
  have hw : vecNorm2 (fun i => R.Lσ * (|D.rhat i - D.r i|
            + D.α * R.θG * (∑ j : Fin (s * b), D.H_L i j * |D.d j|) + D.qcEx R i)
          + |D.dhat i - D.δ (D.zhat i) (D.y i)|) ≤ (D.budget R Ks nH nY βY).Q := by
    refine (vecNorm2_add_le _ _).trans ?_
    rw [vecNorm2_smul, abs_of_nonneg hR.Lσ, vecNorm2_abs]
    refine add_le_add (mul_le_mul_of_nonneg_left
      ((vecNorm2_add3_le _ _ _).trans ?_) hR.Lσ) hσ
    rw [vecNorm2_abs, vecNorm2_smul, abs_of_nonneg hαθ]
    exact add_le_add (add_le_add hqr le_rfl) hBc
  have hfinal : vecNorm2 D.ε ≤
      Ks * (D.budget R Ks nH nY βY).Q + (D.budget R Ks nH nY βY).τ * vecNorm2 D.ε := by
    refine (hfb.trans (mul_le_mul_of_nonneg_left (add_le_add hw le_rfl) hKs0)).trans
      (le_of_eq ?_)
    show _ = Ks * (D.budget R Ks nH nY βY).Q
      + Ks * R.Lσ * (D.α * (R.θG * nH) + D.α * R.ψc s b * (1 + R.θG) * nH) * vecNorm2 D.ε
    ring
  rw [LocalBudget.epsBound, le_div_iff₀ (sub_pos.mpr hτ)]
  show _ ≤ Ks * (D.budget R Ks nH nY βY).Q
  linarith

/-! ## Lemma A.1(v) and (vi) -/

/-- **Descent-direction error in the 2-norm** (Lemma A.1(v)).

With `e_outer := ĝ - Yᵀ d̂`, the entrywise bound
`|e_outer| ≤ θ_g |Y|ᵀ |d̂|` (hypothesis `hv`), `|d̂| ≤ |d| + |ε|`, and
`‖|Y|ᵀ |ε|‖₂ ≤ βY ‖ε‖₂` (hypothesis `hβ`) give

  `‖e_outer‖₂ ≤ θ_g T_g + θ_g βY ‖ε‖₂ = B_g + κ_g ‖ε‖₂` (Eq. (9)). -/
theorem descent_error_norm_le (R : KernelParams) (Ks nH nY βY : ℝ) (hR : R.Nonneg)
    (hβ : rectOpNorm2Le (fun (k : Fin n) (i : Fin (s * b)) => |D.Y i k|) βY)
    (hv : ∀ k, |D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i| ≤
      R.θg * ∑ i : Fin (s * b), |D.Y i k| * |D.dhat i|) :
    vecNorm2 (fun k => D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i) ≤
      (D.budget R Ks nH nY βY).Bg + (D.budget R Ks nH nY βY).κg * vecNorm2 D.ε := by
  have hθg := hR.θg_nonneg
  have hβε := hβ (fun i => |D.ε i|)
  rw [vecNorm2_abs] at hβε
  have hentry : ∀ k, |D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i| ≤
      R.θg * ((∑ i : Fin (s * b), |D.Y i k| * |D.d i|)
        + rectMatMulVec (fun (k : Fin n) (i : Fin (s * b)) => |D.Y i k|)
            (fun i => |D.ε i|) k) := by
    intro k
    refine (hv k).trans (mul_le_mul_of_nonneg_left ?_ hθg)
    simp only [rectMatMulVec, ← Finset.sum_add_distrib, ← mul_add]
    refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    have h : D.dhat i = D.d i + D.ε i := by simp only [ε]; ring
    rw [h]
    exact abs_add_le _ _
  refine (scaled_error_vecNorm2 R.θg hθg _ _ hentry).trans ?_
  show _ ≤ R.θg * D.Tg + R.θg * βY * vecNorm2 D.ε
  rw [mul_assoc, ← mul_add]
  exact mul_le_mul_of_nonneg_left
    ((vecNorm2_add_le _ _).trans (add_le_add le_rfl hβε)) hθg

/-- **Weight-update error** (Lemma A.1(vi)).

With `e_AXPY := x̂⁽ˢ⁾ - (x + α ĝ)`, the update requirement `IsComputed.update`
gives `|e_AXPY| ≤ u_x |x + α ĝ| + u_x (1 + u_x) α |ĝ|`. Since
`x + α ĝ = x⁽ˢ⁾ + α Yᵀ ε + α e_outer` and `ĝ = Yᵀ d + Yᵀ ε + e_outer`,

  `‖e_AXPY‖₂ ≤ u_x ‖x⁽ˢ⁾‖₂ + u_x (1 + u_x) α ‖Yᵀ d‖₂`
  `            + c_x α (‖Yᵀ ε‖₂ + ‖e_outer‖₂) ≤ B_x + κ_x ‖ε‖₂` (Eq. (9)).

The bound `‖Yᵀ ε‖₂ ≤ nY ‖ε‖₂` (`hY`) and the 2-norm bound of Lemma A.1(v) on
`e_outer` (`hvn`) are hypotheses. -/
theorem update_error_norm_le (R : KernelParams) (zmax Ks nH nY βY : ℝ)
    (hR : R.Nonneg) (hα : 0 ≤ D.α) (hex : D.IsExact) (hcomp : D.IsComputed R zmax)
    (hY : rectOpNorm2Le (finiteTranspose D.Y) nY)
    (hvn : vecNorm2 (fun k => D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i) ≤
      (D.budget R Ks nH nY βY).Bg + (D.budget R Ks nH nY βY).κg * vecNorm2 D.ε) :
    vecNorm2 (fun k => D.xhat k - (D.x k + D.α * D.ghat k)) ≤
      (D.budget R Ks nH nY βY).Bx + (D.budget R Ks nH nY βY).κx * vecNorm2 D.ε := by
  have hux := hR.ux
  have hc : 0 ≤ R.ux * (2 + R.ux) * D.α := mul_nonneg (mul_nonneg hux (by linarith)) hα
  have hc' : 0 ≤ R.ux * (1 + R.ux) * D.α := mul_nonneg (mul_nonneg hux (by linarith)) hα
  have hentry : ∀ k, |D.xhat k - (D.x k + D.α * D.ghat k)| ≤
      R.ux * |D.xs k| + R.ux * (1 + R.ux) * D.α * |D.Ytd k|
        + R.ux * (2 + R.ux) * D.α * |rectMatMulVec (finiteTranspose D.Y) D.ε k|
        + R.ux * (2 + R.ux) * D.α
            * |D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i| := by
    intro k
    obtain ⟨ϑ₃, ϑ₄, h3, h4, hk⟩ := hcomp.update k
    have hg : D.ghat k = D.Ytd k + rectMatMulVec (finiteTranspose D.Y) D.ε k
        + (D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i) := by
      rw [D.Yt_dhat_eq k]; ring
    have hx : D.x k + D.α * D.ghat k
        = D.xs k + D.α * rectMatMulVec (finiteTranspose D.Y) D.ε k
          + D.α * (D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i) := by
      rw [hex.update k, D.Yt_dhat_eq k]; ring
    have hG := (congrArg abs hg).le.trans (abs_add_three _ _ _)
    have hX := (congrArg abs hx).le.trans (abs_add_three _ _ _)
    rw [abs_mul, abs_mul, abs_of_nonneg hα] at hX
    have h14 : |1 + ϑ₄| ≤ 1 + R.ux :=
      (abs_add_le _ _).trans (by rw [abs_one]; linarith)
    have hsplit : D.xhat k - (D.x k + D.α * D.ghat k)
        = (D.x k + D.α * D.ghat k) * ϑ₄ + D.α * D.ghat k * ϑ₃ * (1 + ϑ₄) := by
      rw [hk]; ring
    have hαG := mul_nonneg hα ((abs_nonneg _).trans hG)
    have h1 := mul_le_mul hX h4 (abs_nonneg ϑ₄) ((abs_nonneg _).trans hX)
    have h2 := mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left hG hα) h3 (abs_nonneg ϑ₃) hαG)
      h14 (abs_nonneg _) (mul_nonneg hαG hux)
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg hα]
    exact (add_le_add h1 h2).trans (le_of_eq (by ring))
  have hYε := hY D.ε
  calc
    vecNorm2 (fun k => D.xhat k - (D.x k + D.α * D.ghat k))
        ≤ R.ux * vecNorm2 D.xs + R.ux * (1 + R.ux) * D.α * vecNorm2 D.Ytd
          + R.ux * (2 + R.ux) * D.α * vecNorm2 (rectMatMulVec (finiteTranspose D.Y) D.ε)
          + R.ux * (2 + R.ux) * D.α
              * vecNorm2 (fun k => D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i) := by
          refine (vecNorm2_le_of_abs_le _ _ hentry).trans
            ((vecNorm2_add_le _ _).trans (add_le_add ((vecNorm2_add3_le _ _ _).trans ?_) ?_))
          · simp only [vecNorm2_smul, vecNorm2_abs, abs_of_nonneg hux, abs_of_nonneg hc,
              abs_of_nonneg hc']
            exact le_rfl
          · simp only [vecNorm2_smul, vecNorm2_abs, abs_of_nonneg hc]
            exact le_rfl
    _ ≤ R.ux * vecNorm2 D.xs + R.ux * (1 + R.ux) * D.α * vecNorm2 D.Ytd
          + R.ux * (2 + R.ux) * D.α * (nY * vecNorm2 D.ε)
          + R.ux * (2 + R.ux) * D.α * ((D.budget R Ks nH nY βY).Bg
              + (D.budget R Ks nH nY βY).κg * vecNorm2 D.ε) :=
          add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_left hYε hc))
            (mul_le_mul_of_nonneg_left hvn hc)
    _ = _ := by
          show _ = R.ux * vecNorm2 D.xs + R.ux * (1 + R.ux) * D.α * vecNorm2 D.Ytd
              + R.ux * (2 + R.ux) * D.α * (D.budget R Ks nH nY βY).Bg
            + R.ux * (2 + R.ux) * D.α * (nY + (D.budget R Ks nH nY βY).κg) * vecNorm2 D.ε
          ring

/-! ## Theorem 5.6 from the kernel bounds -/

/-- **Theorem 5.6 from the entrywise kernel bounds.**

For one outer iteration `D` with exact inner loop `IsExact` and computed
quantities satisfying `IsComputed`, with `|ẑ| ≤ z_max`, a residual that is
`L_σ`-Lipschitz in the margin, and `τ < 1`,

  `‖ε‖₂ ≤ K_s Q / (1 - τ)` (Eq. (21)) and `‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ ρ_block` (Eq. (11)).

The second bound follows from the decomposition Eq. (22),
`x̂⁽ˢ⁾ - x⁽ˢ⁾ = α Yᵀ ε + α e_outer + e_AXPY`, with Lemma A.1(v) and (vi):
`‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ A_out ‖ε‖₂ + B_out`.

Hypotheses that are not derived here: the entrywise bounds `hi`, `hii`, `hiii`,
`hv` of Lemma A.1(i), (ii), (iii), (v); the bound `hBc` on `‖q_c^ex‖₂`; and the
bounds `hKs`, `hH`, `hY`, `hβ` by which `Ks`, `nH`, `nY`, `βY` dominate `K_s`,
`‖H_L‖₂`, `‖Y‖₂`, `β_Y`. The budget `D.budget R Ks nH nY βY` is evaluated at
these four scalars. -/
theorem local_error_of_kernel_bounds (R : KernelParams) (zmax Ks nH nY βY : ℝ)
    (hs : 0 < s) (hR : R.Nonneg) (hα : 0 ≤ D.α)
    (hLip : ∀ (i : Fin (s * b)) (r r' : ℝ),
      |D.δ r (D.y i) - D.δ r' (D.y i)| ≤ R.Lσ * |r - r'|)
    (hex : D.IsExact) (hcomp : D.IsComputed R zmax)
    (hz : ∀ i, |D.zhat i| ≤ zmax)
    (hKs0 : 0 ≤ Ks)
    (hKs : opNorm2Le (neumannSum (s * b) (D.Nmat R.Lσ) (s - 1)) Ks)
    (hH : opNorm2Le D.H_L nH)
    (hY0 : 0 ≤ nY) (hY : rectOpNorm2Le (finiteTranspose D.Y) nY)
    (hβ0 : 0 ≤ βY)
    (hβ : rectOpNorm2Le (fun (k : Fin n) (i : Fin (s * b)) => |D.Y i k|) βY)
    (hi : ∀ i, |D.rhat i - D.r i| ≤ R.θr * ∑ k : Fin n, |D.Y i k| * |D.x k|)
    (hii : ∀ i j, |D.Ghat i j - D.G i j| ≤ R.θG * D.H i j)
    (hiii : ∀ i,
      |D.zhat i - D.rhat i - D.α * ∑ j : Fin (s * b), D.Ghat_L i j * D.dhat j| ≤
        D.qcEx R i
          + D.α * R.ψc s b * (1 + R.θG) * ∑ j : Fin (s * b), D.H_L i j * |D.ε j|)
    (hBc : vecNorm2 (D.qcEx R) ≤ (D.budget R Ks nH nY βY).Bc)
    (hv : ∀ k, |D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i| ≤
      R.θg * ∑ i : Fin (s * b), |D.Y i k| * |D.dhat i|)
    (hτ : (D.budget R Ks nH nY βY).τ < 1) :
    vecNorm2 D.ε ≤ (D.budget R Ks nH nY βY).epsBound ∧
      vecNorm2 (fun k => D.xhat k - D.xs k) ≤ (D.budget R Ks nH nY βY).ρblock := by
  have hε := D.residual_history_error_le R zmax Ks nH nY βY hs hR hα hLip hex hcomp hz
    hKs0 hKs hH hi hii hiii hBc hτ
  refine ⟨hε, ?_⟩
  have hvn := D.descent_error_norm_le R Ks nH nY βY hR hβ hv
  have hax := D.update_error_norm_le R zmax Ks nH nY βY hR hα hex hcomp hY hvn
  have hdec := master_decomposition_rect D.α nY hα (finiteTranspose D.Y) D.ε
    (fun k => D.ghat k - ∑ i : Fin (s * b), D.Y i k * D.dhat i)
    (fun k => D.xhat k - (D.x k + D.α * D.ghat k)) (fun k => D.xhat k - D.xs k) hY
    (fun k => by beta_reduce; rw [hex.update k, D.Yt_dhat_eq k]; ring)
  have hκg : 0 ≤ (D.budget R Ks nH nY βY).κg := mul_nonneg hR.θg_nonneg hβ0
  have hA : 0 ≤ (D.budget R Ks nH nY βY).Aout :=
    add_nonneg (add_nonneg (mul_nonneg hα hY0) (mul_nonneg hα hκg))
      (mul_nonneg (mul_nonneg (mul_nonneg hR.ux (add_nonneg zero_le_two hR.ux)) hα)
        (add_nonneg hY0 hκg))
  have hsum : vecNorm2 (fun k => D.xhat k - D.xs k) ≤
      (D.budget R Ks nH nY βY).Aout * vecNorm2 D.ε + (D.budget R Ks nH nY βY).Bout := by
    refine (hdec.trans (add_le_add (add_le_add le_rfl
      (mul_le_mul_of_nonneg_left hvn hα)) hax)).trans (le_of_eq ?_)
    show _ = (D.α * nY + D.α * (D.budget R Ks nH nY βY).κg + (D.budget R Ks nH nY βY).κx)
        * vecNorm2 D.ε
      + (D.α * (D.budget R Ks nH nY βY).Bg + (D.budget R Ks nH nY βY).Bx)
    ring
  exact hsum.trans (add_le_add (mul_le_mul_of_nonneg_left hε hA) le_rfl)

end OuterIteration

end SStep.CASGD
