-- SStep/CASGD/MixedPrecisionTheorem.lean

import SStep.CASGD.KernelBounds
import SStep.CASGD.CorrectionBound
import SStep.CASGD.LocalTheorem
import SStep.CASGD.Norms
import SStep.CASGD.FirstOrder

/-!
# Theorem 5.6 and Corollary 5.7

* `OuterIteration.mixed_precision_local_error`: Theorem 5.6 for one outer
  iteration `D` that satisfies `IsExact` and `IsComputed`, with `K_s`,
  `‖H_L‖₂`, `‖Y‖₂`, and `β_Y` replaced by arbitrary valid bounds.
* `OuterIteration.mixed_precision_local_error_paper`: the same with the
  quantities of the paper, i.e. the exact operator 2-norms
  (`OuterIteration.paperBudget`).
* `OuterIteration.uniform_precision_local_error`: Corollary 5.7.

The hypotheses on the computed quantities are the requirements of
`OuterIteration.IsComputed`: the storage model, the kernel-factor requirement
Eq. (2), the AllReduce requirement Eq. (5), the correction requirement in the
coefficients of `CorrectionCoeffs`, Assumption 5.2 for the residual kernel, and
the two-rounding weight update. Under the rounding model, `KernelInstances`
derives the margin kernel and margin AllReduce requirements, `CorrectionBound`
derives the correction requirement row by row from the arithmetic of Eq. (18),
and `ResidualKernel` proves the residual bounds of Lemma A.3. The Gram matrix
and descent-direction kernels are not instantiated.
Lemma A.1(i), (ii), (v) are proved in `KernelBounds`, Lemma A.1(iii) in
`CorrectionBound`, and Lemma A.1(iv), (vi) and the feedback and assembly steps
in `LocalTheorem`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

/-- **Mixed-precision local error** (Theorem 5.6), with valid bounds in place
of the four norms.

Let `D` be one outer iteration whose exact quantities satisfy `IsExact` and
whose computed quantities satisfy `IsComputed R zmax`, let the residual be
`L_σ`-Lipschitz in the margin for every label of the block (Assumption 5.2;
`logisticResidual_lipschitz_binary` gives `L_σ = 1/4` for labels in
`{-1, +1}`), and let every computed
corrected margin satisfy `|ẑ_i| ≤ z_max`. Let `Ks`, `nY`, `βY` be nonnegative
numbers and `nH` a number with

  `‖(I - L_σ α |G_L|)⁻¹ v‖₂ ≤ Ks ‖v‖₂`,  `‖H_L v‖₂ ≤ nH ‖v‖₂`,
  `‖Yᵀ v‖₂ ≤ nY ‖v‖₂`,  `‖|Y|ᵀ v‖₂ ≤ βY ‖v‖₂`

for all `v`, where `(I - L_σ α |G_L|)⁻¹` is the finite Neumann sum
(`strictBlockLower_neumannSum_inverse`). If `τ < 1` for the budget
`D.budget R Ks nH nY βY`, then

  `‖d̂ - d‖₂ ≤ K_s Q / (1 - τ)`  and  `‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ ρ_block`  (Eq. (11)).

The constants are those of Eq. (8) to Eq. (11) with the correction
coefficients of `R.corr`; for `R.corr = CorrectionCoeffs.paper s b u_c` with
`(s - 1) b u_c < 1` they are the displayed ones (`KernelParams.ψc_paper`,
`LocalBudget.Bc_paper`), and for
`CorrectionCoeffs.remark` those of Remark A.2. -/
theorem mixed_precision_local_error (R : KernelParams) (zmax Ks nH nY βY : ℝ)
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
    (hτ : (D.budget R Ks nH nY βY).τ < 1) :
    vecNorm2 D.ε ≤ (D.budget R Ks nH nY βY).epsBound ∧
      vecNorm2 (fun k => D.xhat k - D.xs k) ≤ (D.budget R Ks nH nY βY).ρblock :=
  D.local_error_of_kernel_bounds R zmax Ks nH nY βY hs hR hα hLip hex hcomp hz
    hKs0 hKs hH hY0 hY hβ0 hβ
    (D.margin_error_abs R zmax hR hcomp) (D.gram_error_abs R zmax hR hcomp)
    (D.correction_error_abs R zmax hR hα hcomp
      (D.margin_error_abs R zmax hR hcomp) (D.gram_error_abs R zmax hR hcomp))
    (D.qcEx_norm_le R Ks nH nY βY hR hα) (D.descent_error_abs R zmax hR hcomp) hτ

/-- The budget of Theorem 5.6 with the quantities of the paper:
`K_s = ‖(I - L_σ α |G_L|)⁻¹‖₂` (Eq. (6)), `‖H_L‖₂`, `‖Y‖₂`, and
`β_Y = ‖|Y|‖₂`, each an exact operator 2-norm. -/
noncomputable def paperBudget (R : KernelParams) : LocalBudget :=
  D.budget R (opNorm2 (neumannSum (s * b) (D.Nmat R.Lσ) (s - 1))) (opNorm2 D.H_L)
    (rectOpNorm2 D.Y) (rectOpNorm2 (fun (i : Fin (s * b)) (k : Fin n) => |D.Y i k|))

/-- **Mixed-precision local error** (Theorem 5.6) with the constants of the
paper: under the hypotheses of `mixed_precision_local_error`, if `τ < 1` for
`D.paperBudget R`, then `‖d̂ - d‖₂ ≤ K_s Q / (1 - τ)` and
`‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ ρ_block`. -/
theorem mixed_precision_local_error_paper (R : KernelParams) (zmax : ℝ)
    (hs : 0 < s) (hR : R.Nonneg) (hα : 0 ≤ D.α)
    (hLip : ∀ (i : Fin (s * b)) (r r' : ℝ),
      |D.δ r (D.y i) - D.δ r' (D.y i)| ≤ R.Lσ * |r - r'|)
    (hex : D.IsExact) (hcomp : D.IsComputed R zmax)
    (hz : ∀ i, |D.zhat i| ≤ zmax)
    (hτ : (D.paperBudget R).τ < 1) :
    vecNorm2 D.ε ≤ (D.paperBudget R).epsBound ∧
      vecNorm2 (fun k => D.xhat k - D.xs k) ≤ (D.paperBudget R).ρblock :=
  D.mixed_precision_local_error R zmax _ _ _ _ hs hR hα hLip hex hcomp hz
    (opNorm2_nonneg _) (D.opNorm2Le_neumannSum_Nmat R.Lσ)
    D.opNorm2Le_H_L
    (rectOpNorm2_nonneg _) D.rectOpNorm2Le_transpose_Y
    (rectOpNorm2_nonneg _) D.rectOpNorm2Le_transpose_abs_Y hτ

end OuterIteration

/-- The coefficients of Corollary 5.7: all nine precision choices at the unit
roundoff `u`, single-format kernels (`φ_r = φ_G = γ_{n_loc}^{(u)}`,
`φ_g = γ_{sb}^{(u)}`), and `κ_{AR,r} = κ_{AR,G} = C(P) u`. -/
noncomputable def KernelParams.uniform (s b nloc : ℕ) (u CP Lσ Cδ Dδ : ℝ) : KernelParams where
  Lσ := Lσ
  uA := u
  φr := gammaQ nloc u
  κr := CP * u
  φG := gammaQ nloc u
  κG := CP * u
  corr := CorrectionCoeffs.paper s b u
  Cδ := Cδ
  uσ := u
  Dδ := Dδ
  φg := gammaQ (s * b) u
  ux := u

/-- The coefficients of Corollary 5.7 are nonnegative when `n_loc u < 1` and
`s b u < 1`. -/
theorem KernelParams.uniform_nonneg (s b nloc : ℕ) {u CP Lσ Cδ Dδ : ℝ}
    (hu : 0 ≤ u) (hCP : 0 ≤ CP) (hLσ : 0 ≤ Lσ) (hCδ : 0 ≤ Cδ) (hDδ : 0 ≤ Dδ)
    (hnloc : (nloc : ℝ) * u < 1) (hsb : ((s * b : ℕ) : ℝ) * u < 1)
    (hc : (((s - 1) * b : ℕ) : ℝ) * u < 1) :
    (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ).Nonneg := by
  obtain ⟨har, haG, hac⟩ := CorrectionCoeffs.paper_nonneg s b u hu hc
  exact
    { Lσ := hLσ, uA := hu, φr := gammaQ_nonneg nloc hu hnloc, κr := mul_nonneg hCP hu,
      φG := gammaQ_nonneg nloc hu hnloc, κG := mul_nonneg hCP hu,
      ar := har, aG := haG, ac := hac, Cδ := hCδ, uσ := hu, Dδ := hDδ,
      φg := gammaQ_nonneg (s * b) hu hsb, ux := hu }

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

/-- **Uniform-precision local error** (Corollary 5.7).

Let all nine precision choices have unit roundoff `u`, with single-format
kernels and `κ_{AR,r} = κ_{AR,G} = C(P) u` (`KernelParams.uniform`), and let
`n_loc u < 1`, `s b u < 1`, and `τ < 1`. Write `B` for the budget of
Theorem 5.6 at these coefficients. Then

1. `‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ ρ_block`;
2. the first-order sum `∑_* E_*` of Eq. (12), with the first-order kernel
   factors `n_loc u`, `n_loc u`, `s b u`, satisfies `∑_* E_* ≤ ρ_block`;
3. `∑_* E_* ≤ E_step + E_r + E_G + E_inner + E_σ` (Eq. (13), (14)).

As the paper states, the grouped sum in item 3 bounds only the first-order
part of `ρ_block`, not the error. -/
theorem uniform_precision_local_error (nloc : ℕ) (u CP Lσ Cδ Dδ zmax : ℝ)
    (hs : 0 < s) (hu : 0 ≤ u) (hCP : 0 ≤ CP) (hLσ : 0 ≤ Lσ) (hCδ : 0 ≤ Cδ)
    (hDδ : 0 ≤ Dδ) (hnloc : (nloc : ℝ) * u < 1) (hsb : ((s * b : ℕ) : ℝ) * u < 1)
    (hα : 0 ≤ D.α)
    (hLip : ∀ (i : Fin (s * b)) (r r' : ℝ),
      |D.δ r (D.y i) - D.δ r' (D.y i)| ≤ Lσ * |r - r'|)
    (hex : D.IsExact)
    (hcomp : D.IsComputed (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ) zmax)
    (hz : ∀ i, |D.zhat i| ≤ zmax)
    (hτ : (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).τ < 1) :
    vecNorm2 (fun k => D.xhat k - D.xs k) ≤
        (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).ρblock
      ∧
    (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).firstOrderSum u
        ((nloc : ℝ) * u) ((nloc : ℝ) * u) (((s * b : ℕ) : ℝ) * u) ≤
        (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).ρblock
      ∧
    (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).firstOrderSum u
        ((nloc : ℝ) * u) ((nloc : ℝ) * u) (((s * b : ℕ) : ℝ) * u) ≤
      (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).E_step u
        + (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).E_r u nloc CP
        + (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).E_G u nloc CP
        + (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).E_inner u
        + (D.paperBudget (KernelParams.uniform s b nloc u CP Lσ Cδ Dδ)).E_σ u := by
  have hc : (((s - 1) * b : ℕ) : ℝ) * u < 1 := by
    have hle : (((s - 1) * b : ℕ) : ℝ) ≤ ((s * b : ℕ) : ℝ) := by
      exact_mod_cast Nat.mul_le_mul_right b (Nat.sub_le s 1)
    exact lt_of_le_of_lt (mul_le_mul_of_nonneg_right hle hu) hsb
  have hR := KernelParams.uniform_nonneg s b nloc hu hCP hLσ hCδ hDδ hnloc hsb hc
  have hKs : 0 ≤ opNorm2 (neumannSum (s * b) (D.Nmat Lσ) (s - 1)) := opNorm2_nonneg _
  have hY : 0 ≤ rectOpNorm2 D.Y := rectOpNorm2_nonneg _
  refine ⟨(D.mixed_precision_local_error_paper _ zmax hs hR hα hLip hex hcomp hz hτ).2,
    sub_nonneg.mp ?_, ?_⟩
  · exact LocalBudget.ρblock_sub_firstOrderSum_nonneg _ hR rfl hu hc hα hKs
      (opNorm2_nonneg _) hY (rectOpNorm2_nonneg _) (vecNorm2_nonneg _) (vecNorm2_nonneg _)
      (Real.sqrt_nonneg _) (vecNorm2_nonneg _) (vecNorm2_nonneg _) hτ
      (le_gammaQ nloc hu hnloc) (le_gammaQ nloc hu hnloc) (le_gammaQ (s * b) hu hsb)
  · exact LocalBudget.firstOrderSum_le_grouped _ rfl rfl rfl rfl rfl
      (le_gammaQ nloc hu hnloc) (le_gammaQ nloc hu hnloc) (le_gammaQ (s * b) hu hsb)
      D.Ytd_norm_le hu hα hY hKs hLσ (vecNorm2_nonneg _) (vecNorm2_nonneg _)
      (vecNorm2_nonneg _)

end OuterIteration

end SStep.CASGD
