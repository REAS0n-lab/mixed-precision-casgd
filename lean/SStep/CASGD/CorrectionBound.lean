-- SStep/CASGD/CorrectionBound.lean

import SStep.CASGD.LocalModel

/-!
# Correction error: Lemma A.1(iii) and Remark A.2

The correction requirement `OuterIteration.IsComputed.correction` is stated in
the three coefficients `ar`, `aG`, `ac` of `CorrectionCoeffs`. This module
proves Lemma A.1(iii) once for general nonnegative coefficients and relates
the two coefficient choices of the paper to their arithmetic models.

* `OuterIteration.correction_error_abs`: `|q_c| ≤ q_c^ex + M_c |ε|` with
  `M_c = α ψ_c (1 + θ_G) H_L` (Lemma A.1(iii)). The bounds of Lemma A.1(i) and
  (ii) are hypotheses.
* `OuterIteration.qcEx_norm_le`: `‖q_c^ex‖₂ ≤ B_c` (Eq. (19)), with the
  blockwise Cauchy–Schwarz step that produces `T_c` of Eq. (7).
* `KernelParams.ψc_paper`, `LocalBudget.Bc_paper`: for
  `CorrectionCoeffs.paper`, `ψ_c` and `B_c` are those of Eq. (8) and Eq. (9).
* `KernelParams.ψc_remark`, `LocalBudget.Bc_remark`: for
  `CorrectionCoeffs.remark`, `ψ_c` and `B_c` are those of Remark A.2, and
  `CorrectionCoeffs.remark_zero` is the reduction to Eq. (9).
* `CorrectionCoeffs.remark_nonneg`, `CorrectionCoeffs.paper_nonneg`: the
  coefficients are nonnegative.
* `correction_abs_le_of_remark_model`, `correction_abs_le_of_paper_model`: the
  arithmetic models of Remark A.2 and of the proof of Lemma A.1(iii) imply the
  three-coefficient requirement, for one row (Eq. (18)).

The condition `(s - 1) b u_c < 1` under which `γ_c` is defined is a hypothesis
wherever `γ_c` is manipulated.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## The factor `γ_q^{(u)}` -/

private theorem gammaQ_eq (q : ℕ) (u : ℝ) (hq : (q : ℝ) * u < 1) :
    gammaQ q u = (q : ℝ) * u * (1 + gammaQ q u) := by
  have h : 1 - (q : ℝ) * u ≠ 0 := by linarith
  unfold gammaQ
  field_simp
  ring

private theorem gammaQ_le {q' q : ℕ} {u : ℝ} (hqq : q' ≤ q) (hu : 0 ≤ u)
    (hq : (q : ℝ) * u < 1) :
    gammaQ q' u ≤ (q' : ℝ) * u * (1 + gammaQ q u) := by
  have hle : (q' : ℝ) * u ≤ (q : ℝ) * u :=
    mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hqq) hu
  have hone : 1 + gammaQ q u = 1 / (1 - (q : ℝ) * u) := by
    have h : 1 - (q : ℝ) * u ≠ 0 := by linarith
    unfold gammaQ
    field_simp
    ring
  rw [hone, ← div_eq_mul_one_div]
  exact div_le_div_of_nonneg_left (mul_nonneg (Nat.cast_nonneg _) hu) (by linarith)
    (by linarith)

/-! ## The coefficients of Eq. (9) and of Remark A.2 -/

/-- With no converted operand (`cc = 0`) and an exact output store
(`u_{c,out} = 0`), the coefficients of Remark A.2 are those of Eq. (9). -/
theorem CorrectionCoeffs.remark_zero (s b : ℕ) (uc ucin : ℝ) :
    CorrectionCoeffs.remark s b uc ucin 0 0 = CorrectionCoeffs.paper s b uc := by
  simp only [remark, paper, CorrectionCoeffs.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> ring

/-- The coefficients of Remark A.2 are nonnegative if `u_c`, `u_{c,in}`,
`u_{c,out}` are nonnegative and `(s - 1) b u_c < 1`. -/
theorem CorrectionCoeffs.remark_nonneg (s b : ℕ) (uc ucin ucout : ℝ) (cc : ℕ)
    (huc : 0 ≤ uc) (hucin : 0 ≤ ucin) (hucout : 0 ≤ ucout)
    (hq : (((s - 1) * b : ℕ) : ℝ) * uc < 1) :
    0 ≤ (remark s b uc ucin ucout cc).ar ∧ 0 ≤ (remark s b uc ucin ucout cc).aG ∧
      0 ≤ (remark s b uc ucin ucout cc).ac := by
  have h1 : (1 : ℝ) ≤ (1 + uc) * (1 + ucout) :=
    one_le_mul_of_one_le_of_one_le (by linarith) (by linarith)
  have hP : (1 : ℝ) ≤ (1 + uc) ^ 2 * (1 + ucout) * (1 + ucin) ^ cc :=
    one_le_mul_of_one_le_of_one_le
      (one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) (by linarith))
      (one_le_pow₀ (by linarith))
  have hγ : 0 ≤ gammaQ ((s - 1) * b) uc :=
    div_nonneg (mul_nonneg (Nat.cast_nonneg _) huc) (by linarith)
  refine ⟨by simp only [remark]; linarith, by simp only [remark]; linarith, ?_⟩
  exact mul_nonneg (mul_nonneg (by linarith) (by linarith)) huc

/-- The coefficients of Eq. (9) are nonnegative if `u_c ≥ 0` and
`(s - 1) b u_c < 1`. -/
theorem CorrectionCoeffs.paper_nonneg (s b : ℕ) (uc : ℝ) (huc : 0 ≤ uc)
    (hq : (((s - 1) * b : ℕ) : ℝ) * uc < 1) :
    0 ≤ (paper s b uc).ar ∧ 0 ≤ (paper s b uc).aG ∧ 0 ≤ (paper s b uc).ac := by
  rw [← remark_zero s b uc 0]
  exact remark_nonneg s b uc 0 0 0 huc le_rfl le_rfl hq

/-- **`ψ_c` of Remark A.2.** For the coefficients `CorrectionCoeffs.remark` and
`(s - 1) b u_c < 1`,

  `ψ_c = (1 + ξ)(1 + ν_in)(1 + γ_c) - 1`,

where `1 + ξ = (1 + u_c)²(1 + u_{c,out})`, `1 + ν_in = (1 + u_{c,in})^{cc}`, and
`γ_c = γ_{(s-1)b}^{(u_c)}`. -/
theorem KernelParams.ψc_remark (R : KernelParams) (s b : ℕ) (uc ucin ucout : ℝ) (cc : ℕ)
    (hc : R.corr = CorrectionCoeffs.remark s b uc ucin ucout cc)
    (hq : (((s - 1) * b : ℕ) : ℝ) * uc < 1) :
    R.ψc s b =
      (1 + uc) ^ 2 * (1 + ucout) * (1 + ucin) ^ cc * (1 + gammaQ ((s - 1) * b) uc) - 1 := by
  have h := gammaQ_eq ((s - 1) * b) uc hq
  simp only [KernelParams.ψc, hc, CorrectionCoeffs.remark]
  linear_combination (-((1 + uc) ^ 2 * (1 + ucout) * (1 + ucin) ^ cc)) * h

/-- **`ψ_c` of Eq. (8).** For the coefficients `CorrectionCoeffs.paper` and
`(s - 1) b u_c < 1`, `ψ_c = (1 + u_c)²(1 + γ_c) - 1` with
`γ_c = γ_{(s-1)b}^{(u_c)}`. -/
theorem KernelParams.ψc_paper (R : KernelParams) (s b : ℕ) (uc : ℝ)
    (hc : R.corr = CorrectionCoeffs.paper s b uc)
    (hq : (((s - 1) * b : ℕ) : ℝ) * uc < 1) :
    R.ψc s b = (1 + uc) ^ 2 * (1 + gammaQ ((s - 1) * b) uc) - 1 := by
  simpa using R.ψc_remark s b uc 0 0 0
    (hc.trans (CorrectionCoeffs.remark_zero s b uc 0).symm) hq

/-- **`B_c` of Remark A.2.** For the coefficients `CorrectionCoeffs.remark`,

  `B_c = [(1 + u_c)(1 + u_{c,out}) - 1](1 + θ_r) T_r
    + α [(1 + ξ)(1 + ν_in) - 1 + ψ_c θ_G] T_G + α (1 + ξ)(1 + ν_in)(1 + γ_c) u_c T_c`,

where `1 + ξ = (1 + u_c)²(1 + u_{c,out})` and `1 + ν_in = (1 + u_{c,in})^{cc}`. -/
theorem LocalBudget.Bc_remark (B : LocalBudget) (uc ucin ucout : ℝ) (cc : ℕ)
    (hc : B.corr = CorrectionCoeffs.remark B.s B.b uc ucin ucout cc) :
    B.Bc = ((1 + uc) * (1 + ucout) - 1) * (1 + B.θr) * B.Tr
      + B.α * ((1 + uc) ^ 2 * (1 + ucout) * (1 + ucin) ^ cc - 1 + B.ψc * B.θG) * B.TG
      + B.α * ((1 + uc) ^ 2 * (1 + ucout) * (1 + ucin) ^ cc
          * (1 + gammaQ ((B.s - 1) * B.b) uc) * uc) * B.Tc := by
  simp only [LocalBudget.Bc, hc, CorrectionCoeffs.remark]

/-- **`B_c` of Eq. (9).** For the coefficients `CorrectionCoeffs.paper`,

  `B_c = u_c (1 + θ_r) T_r + α (2 u_c + u_c² + ψ_c θ_G) T_G
    + α u_c (1 + γ_c)(1 + u_c)² T_c`. -/
theorem LocalBudget.Bc_paper (B : LocalBudget) (uc : ℝ)
    (hc : B.corr = CorrectionCoeffs.paper B.s B.b uc) :
    B.Bc = uc * (1 + B.θr) * B.Tr + B.α * (2 * uc + uc ^ 2 + B.ψc * B.θG) * B.TG
      + B.α * uc * (1 + gammaQ ((B.s - 1) * B.b) uc) * (1 + uc) ^ 2 * B.Tc := by
  simp only [LocalBudget.Bc, hc, CorrectionCoeffs.paper]
  ring

/-! ## Arithmetic models of the correction -/

private theorem abs_one_add_mul_sub_one_le {a c u v : ℝ} (ha : |a| ≤ u) (hc : |c| ≤ v) :
    |(1 + a) * (1 + c) - 1| ≤ (1 + u) * (1 + v) - 1 := by
  have h : (1 + a) * (1 + c) - 1 = a + c + a * c := by ring
  have hm : |a * c| ≤ u * v := by
    rw [abs_mul]
    exact mul_le_mul ha hc (abs_nonneg c) ((abs_nonneg a).trans ha)
  rw [h]
  linarith [abs_add_three a c (a * c)]

/-- **Arithmetic model of Remark A.2 implies the correction requirement** (one
row of inner step `j`).

Here `p = (Ĝ_L d̂)_i` and `S = (|Ĝ_L| |d̂|)_i`, so `|p| ≤ S`. The model
assumed, all of it hypotheses, is

  `ẑ = ((r̂ + α (p' + ζ)(1 + ϑ₁))(1 + ϑ₂))(1 + ϑ₃)`,

where

* `p'` is the product formed from the converted operands,
  `|p' - p| ≤ ν_in S` with `ν_in = (1 + u_{c,in})^{cc} - 1`;
* `ζ` is the accumulation error of the GEMV of length `j b` on the converted
  operands, `|ζ| ≤ γ_{jb}^{(u_c)} (1 + ν_in) S`;
* `ϑ₁` is the rounding of the scaling by `α` and `ϑ₂` that of the addition of
  `r̂`, `|ϑ₁|, |ϑ₂| ≤ u_c`;
* `ϑ₃` is the rounding of the output store, `|ϑ₃| ≤ u_{c,out}`.

The margin `r̂` passes through the addition rounding and the output store
only. Under `0 ≤ α`, `0 ≤ u_c`, `0 ≤ u_{c,in}`, `j ≤ s - 1`, and
`(s - 1) b u_c < 1`, the correction error satisfies

  `|ẑ - r̂ - α p| ≤ ar |r̂| + α (aG + ac · j b) S`

with the coefficients `CorrectionCoeffs.remark`. -/
theorem correction_abs_le_of_remark_model (s b j : ℕ) (uc ucin ucout : ℝ) (cc : ℕ)
    (α rhat zhat p p' ζ S ϑ₁ ϑ₂ ϑ₃ : ℝ)
    (hα : 0 ≤ α) (huc : 0 ≤ uc) (hucin : 0 ≤ ucin)
    (hj : j ≤ s - 1) (hq : (((s - 1) * b : ℕ) : ℝ) * uc < 1)
    (hϑ₁ : |ϑ₁| ≤ uc) (hϑ₂ : |ϑ₂| ≤ uc) (hϑ₃ : |ϑ₃| ≤ ucout)
    (hp : |p| ≤ S) (hp' : |p' - p| ≤ ((1 + ucin) ^ cc - 1) * S)
    (hζ : |ζ| ≤ gammaQ (j * b) uc * ((1 + ucin) ^ cc * S))
    (hz : zhat = ((rhat + α * (p' + ζ) * (1 + ϑ₁)) * (1 + ϑ₂)) * (1 + ϑ₃)) :
    |zhat - rhat - α * p| ≤
      (CorrectionCoeffs.remark s b uc ucin ucout cc).ar * |rhat|
        + α * ((CorrectionCoeffs.remark s b uc ucin ucout cc).aG
            + (CorrectionCoeffs.remark s b uc ucin ucout cc).ac * ((j * b : ℕ) : ℝ)) * S := by
  have hS : 0 ≤ S := (abs_nonneg p).trans hp
  have hNS : 0 ≤ (1 + ucin) ^ cc * S := mul_nonneg (pow_nonneg (by linarith) _) hS
  have h2 := abs_one_add_mul_sub_one_le hϑ₂ hϑ₃
  have h3 : |(1 + ϑ₁) * (1 + ϑ₂) * (1 + ϑ₃) - 1| ≤ (1 + uc) ^ 2 * (1 + ucout) - 1 := by
    have h := abs_one_add_mul_sub_one_le (abs_one_add_mul_sub_one_le hϑ₁ hϑ₂) hϑ₃
    have e : (1 + ϑ₁) * (1 + ϑ₂) * (1 + ϑ₃) - 1
        = (1 + ((1 + ϑ₁) * (1 + ϑ₂) - 1)) * (1 + ϑ₃) - 1 := by ring
    rw [e]
    exact h.trans (le_of_eq (by ring))
  have h3' : |(1 + ϑ₁) * (1 + ϑ₂) * (1 + ϑ₃)| ≤ (1 + uc) ^ 2 * (1 + ucout) := by
    have h := abs_add_le ((1 + ϑ₁) * (1 + ϑ₂) * (1 + ϑ₃) - 1) 1
    rw [sub_add_cancel, abs_one] at h
    linarith
  have hg : gammaQ (j * b) uc * ((1 + ucin) ^ cc * S)
      ≤ ((j * b : ℕ) : ℝ) * uc * (1 + gammaQ ((s - 1) * b) uc) * ((1 + ucin) ^ cc * S) :=
    mul_le_mul_of_nonneg_right (gammaQ_le (Nat.mul_le_mul_right b hj) huc hq) hNS
  have t1 := mul_le_mul hp' h3' (abs_nonneg _) ((abs_nonneg _).trans hp')
  have t2 := mul_le_mul hp h3 (abs_nonneg _) hS
  have t3 := mul_le_mul (hζ.trans hg) h3' (abs_nonneg _) ((abs_nonneg _).trans (hζ.trans hg))
  have tr := mul_le_mul_of_nonneg_left h2 (abs_nonneg rhat)
  simp only [← abs_mul] at t1 t2 t3 tr
  have hid : zhat - rhat - α * p
      = rhat * ((1 + ϑ₂) * (1 + ϑ₃) - 1)
        + α * ((p' - p) * ((1 + ϑ₁) * (1 + ϑ₂) * (1 + ϑ₃))
          + p * ((1 + ϑ₁) * (1 + ϑ₂) * (1 + ϑ₃) - 1)
          + ζ * ((1 + ϑ₁) * (1 + ϑ₂) * (1 + ϑ₃))) := by
    rw [hz]
    ring
  have hsum := mul_le_mul_of_nonneg_left
    ((abs_add_three _ _ _).trans (add_le_add (add_le_add t1 t2) t3)) hα
  rw [hid]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul α, abs_of_nonneg hα]
  simp only [CorrectionCoeffs.remark]
  linarith

/-- **Arithmetic model of the proof of Lemma A.1(iii) implies the correction
requirement** (one row of inner step `j`, Eq. (18)).

Here `p = (Ĝ_L d̂)_i` and `S = (|Ĝ_L| |d̂|)_i`, so `|p| ≤ S`. The model
assumed, all of it hypotheses, is `ẑ = (r̂ + α (p + ζ)(1 + ϑ₁))(1 + ϑ₂)` with
`|ζ| ≤ γ_{jb}^{(u_c)} S` and `|ϑ₁|, |ϑ₂| ≤ u_c`. Under `0 ≤ α`, `0 ≤ u_c`,
`j ≤ s - 1`, and `(s - 1) b u_c < 1`,

  `|ẑ - r̂ - α p| ≤ ar |r̂| + α (aG + ac · j b) S`

with the coefficients `CorrectionCoeffs.paper`. The right-hand side dominates
that of Eq. (18) because `γ_{jb}^{(u_c)} ≤ j b u_c (1 + γ_c)`. -/
theorem correction_abs_le_of_paper_model (s b j : ℕ) (uc α rhat zhat p ζ S ϑ₁ ϑ₂ : ℝ)
    (hα : 0 ≤ α) (huc : 0 ≤ uc)
    (hj : j ≤ s - 1) (hq : (((s - 1) * b : ℕ) : ℝ) * uc < 1)
    (hϑ₁ : |ϑ₁| ≤ uc) (hϑ₂ : |ϑ₂| ≤ uc) (hp : |p| ≤ S)
    (hζ : |ζ| ≤ gammaQ (j * b) uc * S)
    (hz : zhat = (rhat + α * (p + ζ) * (1 + ϑ₁)) * (1 + ϑ₂)) :
    |zhat - rhat - α * p| ≤
      (CorrectionCoeffs.paper s b uc).ar * |rhat|
        + α * ((CorrectionCoeffs.paper s b uc).aG
            + (CorrectionCoeffs.paper s b uc).ac * ((j * b : ℕ) : ℝ)) * S := by
  have h := correction_abs_le_of_remark_model s b j uc 0 0 0 α rhat zhat p p ζ S ϑ₁ ϑ₂ 0
    hα huc le_rfl hj hq hϑ₁ hϑ₂ (by simp) hp (by simp) (by simpa using hζ) (by simpa using hz)
  rwa [CorrectionCoeffs.remark_zero] at h

/-! ## Lemma A.1(iii) -/

private theorem KernelParams.Nonneg.θG_nonneg {R : KernelParams} (hR : R.Nonneg) :
    0 ≤ R.θG := by
  have h : (1 : ℝ) ≤ (1 + R.uA) ^ 2 * (1 + R.φG) * (1 + R.κG) :=
    one_le_mul_of_one_le_of_one_le
      (one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith [hR.uA]))
        (by linarith [hR.φG]))
      (by linarith [hR.κG])
  unfold KernelParams.θG
  linarith

private theorem KernelParams.Nonneg.ψc_nonneg {R : KernelParams} (hR : R.Nonneg)
    (s b : ℕ) : 0 ≤ R.ψc s b :=
  add_nonneg hR.aG (mul_nonneg hR.ac (Nat.cast_nonneg _))

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

private theorem abs_G_L_le (i j : Fin (s * b)) : |D.G_L i j| ≤ D.H_L i j :=
  strictBlockLower_abs_le_mask b D.G D.H i j
    ((Finset.abs_sum_le_sum_abs _ _).trans (le_of_eq (by simp [H, abs_mul])))

private theorem abs_Ghat_L_sub_le (R : KernelParams)
    (hii : ∀ i j, |D.Ghat i j - D.G i j| ≤ R.θG * D.H i j) (i j : Fin (s * b)) :
    |D.Ghat_L i j - D.G_L i j| ≤ R.θG * D.H_L i j := by
  unfold Ghat_L G_L H_L strictBlockLower
  split_ifs
  · exact hii i j
  · simp

/-- **Lemma A.1(iii), componentwise bound.** Let the coefficients be
nonnegative and `α ≥ 0`, and let the bounds of Lemma A.1(i),
`|r̂ - r| ≤ θ_r |Y| |x|` (Eq. (16)), and of Lemma A.1(ii),
`|Ĝ - G| ≤ θ_G |Y| |Y|ᵀ` (Eq. (17)), hold; both are hypotheses. Then the
correction error `q_c = ẑ - r̂ - α Ĝ_L d̂` satisfies

  `|q_c| ≤ q_c^ex + M_c |ε|`,   `M_c = α ψ_c (1 + θ_G) H_L`,

with `q_c^ex` of `OuterIteration.qcEx`, which does not depend on `ε`. -/
theorem correction_error_abs (R : KernelParams) (zmax : ℝ) (hR : R.Nonneg)
    (hα : 0 ≤ D.α) (hcomp : D.IsComputed R zmax)
    (hi : ∀ i, |D.rhat i - D.r i| ≤ R.θr * ∑ k : Fin n, |D.Y i k| * |D.x k|)
    (hii : ∀ i j, |D.Ghat i j - D.G i j| ≤ R.θG * D.H i j) :
    ∀ i, |D.zhat i - D.rhat i - D.α * ∑ j : Fin (s * b), D.Ghat_L i j * D.dhat j| ≤
      D.qcEx R i
        + D.α * R.ψc s b * (1 + R.θG) * ∑ j : Fin (s * b), D.H_L i j * |D.ε j| := by
  intro i
  have hθG := hR.θG_nonneg
  have hH : ∀ j, 0 ≤ D.H_L i j := fun j => (abs_nonneg _).trans (D.abs_G_L_le i j)
  have hc0 : 0 ≤ R.corr.aG + R.corr.ac * ((((i : ℕ) / b * b : ℕ)) : ℝ) :=
    add_nonneg hR.aG (mul_nonneg hR.ac (Nat.cast_nonneg _))
  have hcψ : R.corr.aG + R.corr.ac * ((((i : ℕ) / b * b : ℕ)) : ℝ) ≤ R.ψc s b := by
    have hlt : (i : ℕ) / b < s :=
      Nat.div_lt_of_lt_mul (i.isLt.trans_eq (Nat.mul_comm s b))
    have hle : (i : ℕ) / b * b ≤ (s - 1) * b := Nat.mul_le_mul_right b (by omega)
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hle) hR.ac)
  have hr : |D.rhat i| ≤ (1 + R.θr) * ∑ k : Fin n, |D.Y i k| * |D.x k| := by
    have h1 : |D.r i| ≤ ∑ k : Fin n, |D.Y i k| * |D.x k| :=
      (Finset.abs_sum_le_sum_abs _ _).trans (le_of_eq (by simp [abs_mul]))
    linarith [hi i, abs_sub_abs_le_abs_sub (D.rhat i) (D.r i)]
  have hS : ∑ j : Fin (s * b), |D.Ghat_L i j| * |D.dhat j| ≤
      ∑ j : Fin (s * b), |D.G_L i j| * |D.d j|
        + R.θG * ∑ j : Fin (s * b), D.H_L i j * |D.d j|
        + (1 + R.θG) * ∑ j : Fin (s * b), D.H_L i j * |D.ε j| := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    have hG := D.abs_G_L_le i j
    have h1 : |D.Ghat_L i j| ≤ |D.G_L i j| + R.θG * D.H_L i j := by
      linarith [D.abs_Ghat_L_sub_le R hii i j,
        abs_sub_abs_le_abs_sub (D.Ghat_L i j) (D.G_L i j)]
    have h2 : |D.dhat j| ≤ |D.d j| + |D.ε j| := by
      have h := abs_add_le (D.d j) (D.ε j)
      rwa [show D.d j + D.ε j = D.dhat j by simp [ε]] at h
    calc |D.Ghat_L i j| * |D.dhat j|
        ≤ |D.Ghat_L i j| * |D.d j| + |D.Ghat_L i j| * |D.ε j| := by
          rw [← mul_add]
          exact mul_le_mul_of_nonneg_left h2 (abs_nonneg _)
      _ ≤ (|D.G_L i j| + R.θG * D.H_L i j) * |D.d j|
            + ((1 + R.θG) * D.H_L i j) * |D.ε j| :=
          add_le_add (mul_le_mul_of_nonneg_right h1 (abs_nonneg _))
            (mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg _))
      _ = _ := by ring
  have hh : 0 ≤ R.θG * ∑ j : Fin (s * b), D.H_L i j * |D.d j|
      + (1 + R.θG) * ∑ j : Fin (s * b), D.H_L i j * |D.ε j| :=
    add_nonneg
      (mul_nonneg hθG (Finset.sum_nonneg fun j _ => mul_nonneg (hH j) (abs_nonneg _)))
      (mul_nonneg (by linarith)
        (Finset.sum_nonneg fun j _ => mul_nonneg (hH j) (abs_nonneg _)))
  have step1 := (hcomp.correction i).trans (add_le_add
    (mul_le_mul_of_nonneg_left hr hR.ar)
    (mul_le_mul_of_nonneg_left hS (mul_nonneg hα hc0)))
  have step2 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hcψ hα) hh
  simp only [qcEx]
  linarith

private theorem rowScaled_norm_le_Tc :
    vecNorm2 (fun i : Fin (s * b) =>
      ((((i : ℕ) / b * b : ℕ)) : ℝ) * ∑ c : Fin (s * b), |D.G_L i c| * |D.d c|) ≤ D.Tc := by
  have hT : D.TcSq = ∑ i : Fin (s * b), ((((i : ℕ) / b * b : ℕ)) : ℝ) ^ 2
      * ((∑ c : Fin (s * b), D.G_L i c ^ 2)
        * ∑ c : Fin (s * b), if (c : ℕ) / b < (i : ℕ) / b then D.d c ^ 2 else 0) := by
    have hrow : ∀ i : Fin (s * b), (i : ℕ) / b ∈ Finset.range s := fun i =>
      Finset.mem_range.mpr (Nat.div_lt_of_lt_mul (i.isLt.trans_eq (Nat.mul_comm s b)))
    have hgroup : ∀ f : Fin (s * b) → ℕ → ℝ, ∑ i : Fin (s * b), f i ((i : ℕ) / b)
        = ∑ j ∈ Finset.range s, ∑ i : Fin (s * b), if (i : ℕ) / b = j then f i j else 0 := by
      intro f
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_ite_eq, if_pos (hrow i)]
    rw [hgroup fun i j => (((j * b : ℕ) : ℝ)) ^ 2 * ((∑ c : Fin (s * b), D.G_L i c ^ 2)
      * ∑ c : Fin (s * b), if (c : ℕ) / b < j then D.d c ^ 2 else 0)]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [mul_assoc, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    split_ifs <;> simp
  unfold vecNorm2 Tc vecNorm2Sq
  rw [hT]
  refine Real.sqrt_le_sqrt (Finset.sum_le_sum fun i _ => ?_)
  have hg : ∑ c : Fin (s * b), |D.G_L i c| * |D.d c| = ∑ c : Fin (s * b),
      |D.G_L i c| * (if (c : ℕ) / b < (i : ℕ) / b then |D.d c| else 0) :=
    Finset.sum_congr rfl fun c _ => by
      by_cases h : (c : ℕ) / b < (i : ℕ) / b <;> simp [G_L, strictBlockLower, h]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun c => |D.G_L i c|)
    (fun c : Fin (s * b) => if (c : ℕ) / b < (i : ℕ) / b then |D.d c| else 0)
  simp only [sq_abs, ite_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
    at hcs
  rw [mul_pow, hg]
  exact mul_le_mul_of_nonneg_left hcs (sq_nonneg _)

/-- **Lemma A.1(iii), norm of the `ε`-free part** (Eq. (19)). For nonnegative
coefficients and `α ≥ 0`,

  `‖q_c^ex‖₂ ≤ ar (1 + θ_r) T_r + α (aG + ψ_c θ_G) T_G + α ac T_c = B_c`.

The term in `ac` is bounded blockwise by the Cauchy–Schwarz inequality,
`‖|G_{j,<j}| |d_{<j}|‖₂ ≤ ‖G_{j,<j}‖_F ‖d_{<j}‖₂`, which gives `T_c` of
Eq. (7); the other terms use `|G_L| ≤ H_L`. -/
theorem qcEx_norm_le (R : KernelParams) (Ks nH nY βY : ℝ) (hR : R.Nonneg)
    (hα : 0 ≤ D.α) :
    vecNorm2 (D.qcEx R) ≤ (D.budget R Ks nH nY βY).Bc := by
  have h1 : 0 ≤ R.corr.ar * (1 + R.θr) := by
    have h : 1 + R.θr = (1 + R.uA) * (1 + R.φr) * (1 + R.κr) := by
      unfold KernelParams.θr
      ring
    rw [h]
    exact mul_nonneg hR.ar (mul_nonneg (mul_nonneg (by linarith [hR.uA])
      (by linarith [hR.φr])) (by linarith [hR.κr]))
  have h2 : 0 ≤ D.α * R.corr.aG := mul_nonneg hα hR.aG
  have h3 : 0 ≤ D.α * R.corr.ac := mul_nonneg hα hR.ac
  have h4 : 0 ≤ D.α * R.ψc s b * R.θG :=
    mul_nonneg (mul_nonneg hα (hR.ψc_nonneg s b)) hR.θG_nonneg
  have hG : vecNorm2 (fun i : Fin (s * b) => ∑ j : Fin (s * b), |D.G_L i j| * |D.d j|)
      ≤ D.TG :=
    vecNorm2_le_of_abs_le _ _ fun i => by
      rw [abs_of_nonneg
        (Finset.sum_nonneg fun j _ => mul_nonneg (abs_nonneg _) (abs_nonneg _))]
      exact Finset.sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_right (D.abs_G_L_le i j) (abs_nonneg _)
  have hsplit : D.qcEx R = fun i =>
      R.corr.ar * (1 + R.θr) * (∑ k : Fin n, |D.Y i k| * |D.x k|)
        + (D.α * R.corr.aG * (∑ j : Fin (s * b), |D.G_L i j| * |D.d j|)
          + (D.α * R.corr.ac * (((((i : ℕ) / b * b : ℕ)) : ℝ)
              * ∑ j : Fin (s * b), |D.G_L i j| * |D.d j|)
            + D.α * R.ψc s b * R.θG * (∑ j : Fin (s * b), D.H_L i j * |D.d j|))) := by
    funext i
    simp only [qcEx]
    ring
  rw [hsplit]
  refine ((vecNorm2_add_le _ _).trans (add_le_add le_rfl ((vecNorm2_add_le _ _).trans
    (add_le_add le_rfl (vecNorm2_add_le _ _))))).trans ?_
  simp only [vecNorm2_smul, abs_of_nonneg h1, abs_of_nonneg h2, abs_of_nonneg h3,
    abs_of_nonneg h4]
  have hG' := mul_le_mul_of_nonneg_left hG h2
  have hc' := mul_le_mul_of_nonneg_left D.rowScaled_norm_le_Tc h3
  show _ ≤ R.corr.ar * (1 + R.θr) * D.Tr
    + D.α * (R.corr.aG + R.ψc s b * R.θG) * D.TG + D.α * R.corr.ac * D.Tc
  unfold Tr TG at *
  linarith

end OuterIteration

end SStep.CASGD
