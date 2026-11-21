-- SStep/CASGD/ResidualKernel.lean

import SStep.CASGD.Losses

/-!
# Error bounds for residual evaluation (Lemma A.3)

Assumption 5.2 requires the residual kernel to satisfy
`|fl(δ) - δ| ≤ C_δ u_σ D_δ` per component. Lemma A.3 supplies the coefficient
`C_δ` for the kernels of linear and logistic regression. `Losses.lean` proves
the first case of Lemma A.3(i), one rounded subtraction of representable
operands. This file proves the remaining parts.

* Output store (`storedResidual_error_le`). A store at unit roundoff `u`
  follows the storage model of Section 3.2, `|stored - c| ≤ u |c|`. If
  `|c - δ| ≤ E` and `|δ| ≤ D`, then `|stored - δ| ≤ (1 + u) E + u D`.
* Lemma A.3(i), conversion case (`leastSquaresConvertedResidual_error_le`):
  subtraction at `u'`, store at `u`, `|fl(δ) - δ| ≤ (u' + u + u' u) D_δ`, and
  `C_δ = 1 + u' (1 + u) / u`.
* Lemma A.3(ii), Eq. (23) (`logisticKernelResidual_error_le`): the kernel
  `y (1 - 1/(1 + ê))` with a rounded addition, division, and subtraction and an
  exponential of relative error `φ_exp` satisfies
  `|fl(δ) - δ| ≤ E_log(u, φ_exp)`, and `C_δ = E_log(u, φ_exp) / u`, `D_δ = 1`.
  The bound is proved under the hypothesis `u ≤ 1/3`, which every IEEE format
  satisfies; see the docstring of the theorem.
* Lemma A.3(iii) (`logisticStoredKernelResidual_error_le`): the result of (ii)
  stored at `u_σ` satisfies `|fl(δ) - δ| ≤ (1 + u_σ) E_log(u, φ_exp) + u_σ`, and
  `C_δ = 1 + (1 + u_σ) E_log(u, φ_exp) / u_σ`, `D_δ = 1`.

The theorems with suffix `_le_Ddelta` state the bounds as `C_δ * u_σ * D_δ`,
the form of Assumption 5.2 and of `OuterIteration.IsComputed.residualKernel`.
-/

namespace SStep.CASGD

open LeanFpAnalysis.FP
open scoped BigOperators

/-! ## Output store -/

/-- Error of a stored residual. Let `c` approximate `δ` with `|c - δ| ≤ E`, let
`|δ| ≤ D`, and let `stored` be `c` stored at unit roundoff `u ≥ 0`, that is,
`|stored - c| ≤ u |c|` (the storage model of Section 3.2; a hypothesis). Then

  `|stored - δ| ≤ (1 + u) E + u D`.

This is the last step of the proof of Lemma A.3(iii) and the second case of
Lemma A.3(i). -/
theorem storedResidual_error_le (c δ stored E D u : ℝ) (hu : 0 ≤ u)
    (hc : |c - δ| ≤ E) (hδ : |δ| ≤ D) (hstore : |stored - c| ≤ u * |c|) :
    |stored - δ| ≤ (1 + u) * E + u * D := by
  have h1 := abs_sub_le stored c δ
  have h2 : |c| ≤ E + D := by
    have h := abs_add_le (c - δ) δ
    rw [sub_add_cancel] at h
    linarith
  nlinarith [mul_le_mul_of_nonneg_left h2 hu]

/-! ## Linear regression with a converted result -/

/-- Lemma A.3(i), conversion case. The subtraction `y - r` is rounded in a
format `fp'` of unit roundoff `u'` whose operands are exact, and the result is
stored at unit roundoff `u ≥ 0`, `|stored - fl'(y - r)| ≤ u |fl'(y - r)|`
(a hypothesis). If `|δ| ≤ D_δ` for `δ = y - r`, then

  `|stored - δ| ≤ (u' + u + u' u) D_δ`. -/
theorem leastSquaresConvertedResidual_error_le (fp' : FPModel) (u y r stored Ddelta : ℝ)
    (hu : 0 ≤ u) (hres : |leastSquaresResidual y r| ≤ Ddelta)
    (hstore : |stored - leastSquaresRoundedResidual fp' y r| ≤
      u * |leastSquaresRoundedResidual fp' y r|) :
    |stored - leastSquaresResidual y r| ≤ (fp'.u + u + fp'.u * u) * Ddelta := by
  have h := storedResidual_error_le _ _ stored _ Ddelta u hu
    (leastSquaresRoundedResidual_error_le_Ddelta fp' y r Ddelta hres) hres hstore
  linarith

/-- Lemma A.3(i), conversion case, as the residual-kernel bound of
Assumption 5.2: for `0 < u`, the bound of
`leastSquaresConvertedResidual_error_le` equals `C_δ * u * D_δ` with
`C_δ = 1 + u' (1 + u) / u`. -/
theorem leastSquaresConvertedResidual_error_le_Ddelta (fp' : FPModel)
    (u y r stored Ddelta : ℝ) (hu : 0 < u) (hres : |leastSquaresResidual y r| ≤ Ddelta)
    (hstore : |stored - leastSquaresRoundedResidual fp' y r| ≤
      u * |leastSquaresRoundedResidual fp' y r|) :
    |stored - leastSquaresResidual y r| ≤ (1 + fp'.u * (1 + u) / u) * u * Ddelta := by
  refine (leastSquaresConvertedResidual_error_le fp' u y r stored Ddelta hu.le hres
    hstore).trans_eq ?_
  field_simp
  ring

/-! ## Logistic regression -/

/-- The bound `E_log(u, φ_exp) = φ_exp / (4 (1 - φ_exp)) + 2u / (1 - u) + u` of
Eq. (23). -/
noncomputable def Elog (u φexp : ℝ) : ℝ :=
  φexp / (4 * (1 - φexp)) + 2 * u / (1 - u) + u

/-- The logistic residual kernel of Lemma A.3(ii). Given the label `y` and a
computed exponential `ê ≈ exp(-y ẑ)`, it returns `y * fl(1 - fl(1 / fl(1 + ê)))`
with a rounded addition, division, and subtraction. The two multiplications by
`y ∈ {-1, +1}` are exact and are not rounded. -/
noncomputable def logisticKernelResidual (fp : FPModel) (y ehat : ℝ) : ℝ :=
  y * fp.fl_sub 1 (fp.fl_div 1 (fp.fl_add 1 ehat))

/-- The residual `logisticResidual y z` is the function
`δ = y (1 - 1/(1 + exp(-z̄)))`, `z̄ = y z`, of Lemma A.3(ii). The label is the
first argument of `logisticResidual` and the second argument of
`OuterIteration.δ`. -/
theorem logisticResidual_eq_one_sub_inv (y z : ℝ) :
    logisticResidual y z = y * (1 - 1 / (1 + Real.exp (-(y * z)))) := by
  rw [logisticResidual, Real.sigmoid_def, one_div]

/-- Effect of the exponential error. If `|e - exp(-z)| ≤ φ exp(-z)` with
`φ < 1`, then `e > 0` and `π* = 1/(1 + e)` satisfies
`|π* - sigmoid z| ≤ φ / (4 (1 - φ))`: `π* = sigmoid(-ln e)`,
`|ln(e exp z)| ≤ φ / (1 - φ)`, and the sigmoid is `1/4`-Lipschitz. -/
private theorem inv_one_add_sub_sigmoid_le (z e φ : ℝ) (hφ : φ < 1)
    (he : |e - Real.exp (-z)| ≤ φ * Real.exp (-z)) :
    0 < e ∧ |(1 + e)⁻¹ - Real.sigmoid z| ≤ φ / (4 * (1 - φ)) := by
  have hE : 0 < Real.exp (-z) := Real.exp_pos _
  have hz : 0 < Real.exp z := Real.exp_pos z
  have hφ' : 0 < 1 - φ := by linarith
  have hEz : Real.exp (-z) * Real.exp z = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  obtain ⟨h1, h2⟩ := abs_le.mp he
  have he0 : 0 < e := by nlinarith [mul_pos hE hφ']
  have hφE : φ * Real.exp (-z) * Real.exp z = φ := by rw [mul_assoc, hEz, mul_one]
  have hx0 : 0 < e * Real.exp z := mul_pos he0 hz
  have hxl : 1 - φ ≤ e * Real.exp z := by
    nlinarith [mul_le_mul_of_nonneg_right h1 hz.le]
  have hxu : e * Real.exp z ≤ 1 + φ := by
    nlinarith [mul_le_mul_of_nonneg_right h2 hz.le]
  have hlog : |Real.log (e * Real.exp z)| ≤ φ / (1 - φ) := by
    rw [abs_le]
    constructor
    · have h3 := Real.one_sub_inv_le_log_of_pos hx0
      have h4 : (e * Real.exp z)⁻¹ ≤ (1 - φ)⁻¹ := inv_anti₀ hφ' hxl
      have h5 : (1 - φ)⁻¹ = 1 + φ / (1 - φ) := by
        field_simp
        ring
      linarith
    · have h3 := Real.log_le_sub_one_of_pos hx0
      have h4 : φ ≤ φ / (1 - φ) := le_div_self (by linarith) hφ' (by linarith)
      linarith
  have hlip := sigmoid_lipschitz_abs (-Real.log e) z
  rw [show -Real.log e - z = -Real.log (e * Real.exp z) by
    rw [Real.log_mul he0.ne' hz.ne', Real.log_exp]
    ring, abs_neg, Real.sigmoid_def, neg_neg, Real.exp_log he0] at hlip
  refine ⟨he0, hlip.trans ?_⟩
  calc (1 / 4 : ℝ) * |Real.log (e * Real.exp z)| ≤ 1 / 4 * (φ / (1 - φ)) :=
        mul_le_mul_of_nonneg_left hlog (by norm_num)
    _ = φ / (4 * (1 - φ)) := by field_simp

/-- Rounded reciprocal `π̂ = fl(1 / fl(1 + e))` for `e > 0` and `u < 1`:
`π̂ = π* (1 + ϑ₆) / (1 + ϑ₅)` with `π* = 1/(1 + e) ∈ (0, 1]`, so
`|π̂ - π*| ≤ 2u / (1 - u)` and `0 ≤ π̂ ≤ (1 + u) / (1 - u)`. -/
private theorem fl_inv_one_add_bounds (fp : FPModel) (hu : fp.u < 1) (e : ℝ) (he : 0 < e) :
    |fp.fl_div 1 (fp.fl_add 1 e) - (1 + e)⁻¹| ≤ 2 * fp.u / (1 - fp.u) ∧
      0 ≤ fp.fl_div 1 (fp.fl_add 1 e) ∧
      fp.fl_div 1 (fp.fl_add 1 e) ≤ (1 + fp.u) / (1 - fp.u) := by
  have hu' : 0 < 1 - fp.u := by linarith
  have hu0 := fp.u_nonneg
  obtain ⟨ϑ₅, h5, hadd⟩ := fp.model_add 1 e
  obtain ⟨l5, r5⟩ := abs_le.mp h5
  have hd : 0 < 1 + ϑ₅ := by linarith
  have hne : fp.fl_add 1 e ≠ 0 := by
    rw [hadd]
    positivity
  obtain ⟨ϑ₆, h6, hdiv⟩ := fp.model_div 1 _ hne
  obtain ⟨l6, r6⟩ := abs_le.mp h6
  have hp0 : 0 < (1 + e)⁻¹ := by positivity
  have hp1 : (1 + e)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by linarith)
  have hπ : fp.fl_div 1 (fp.fl_add 1 e) = (1 + e)⁻¹ * (1 + ϑ₆) / (1 + ϑ₅) := by
    rw [hdiv, hadd]
    field_simp
  rw [hπ]
  refine ⟨?_, div_nonneg (mul_nonneg hp0.le (by linarith)) hd.le, ?_⟩
  · rw [show (1 + e)⁻¹ * (1 + ϑ₆) / (1 + ϑ₅) - (1 + e)⁻¹ =
        (1 + e)⁻¹ * (ϑ₆ - ϑ₅) / (1 + ϑ₅) by
      field_simp
      ring, abs_div, abs_mul, abs_of_pos hp0, abs_of_pos hd]
    have h65 : |ϑ₆ - ϑ₅| ≤ 2 * fp.u := abs_le.mpr ⟨by linarith, by linarith⟩
    exact div_le_div₀ (by linarith) (by nlinarith [abs_nonneg (ϑ₆ - ϑ₅)]) hu' (by linarith)
  · exact div_le_div₀ (by linarith) (by nlinarith) hu' (by linarith)

/-- Lemma A.3(ii), Eq. (23). Let `y ∈ {-1, +1}`, `z̄ = y ẑ`, and let `ê` be a
computed exponential with `|ê - exp(-z̄)| ≤ φ_exp exp(-z̄)` and `φ_exp < 1`
(a hypothesis on the exponential; it implies `0 ≤ φ_exp`). If `u ≤ 1/3`, the
kernel `logisticKernelResidual` satisfies

  `|fl(δ) - δ| ≤ E_log(u, φ_exp) = φ_exp / (4 (1 - φ_exp)) + 2u / (1 - u) + u`

for every `ẑ`. Lemma A.3 is stated for an IEEE format, for which `u ≤ 1/3`
holds; the rounding model `FPModel` does not imply it, so it is a hypothesis.
The proof of the lemma uses `π̂ ≤ (1 + u)/(1 - u) < 2` to obtain
`|1 - π̂| ≤ 1`, and `(1 + u)/(1 - u) ≤ 2` holds if and only if `u ≤ 1/3`.
The bound does not follow from the rounding model for all `u < 1`: with
`u = 1/2`, `φ_exp = 0`, `y = 1`, `ê = exp(-ẑ) = 1/8`, and relative errors
`-u`, `u`, `u` in the addition, division, and subtraction, the error is
`47/18 > E_log(1/2, 0) = 5/2`.
The paper restricts the computed margins to `|ẑ| ≤ z_max` because a uniform
`φ_exp` is available only on a bounded range. -/
theorem logisticKernelResidual_error_le (fp : FPModel) (y zhat ehat φexp : ℝ)
    (hy : y = -1 ∨ y = 1) (hu : fp.u ≤ 1 / 3) (hφ : φexp < 1)
    (hexp : |ehat - Real.exp (-(y * zhat))| ≤ φexp * Real.exp (-(y * zhat))) :
    |logisticKernelResidual fp y ehat - logisticResidual y zhat| ≤ Elog fp.u φexp := by
  obtain ⟨he0, hsig⟩ := inv_one_add_sub_sigmoid_le (y * zhat) ehat φexp hφ hexp
  obtain ⟨hdiv, hπ0, hπ1⟩ := fl_inv_one_add_bounds fp (by linarith) ehat he0
  unfold logisticKernelResidual logisticResidual Elog
  generalize fp.fl_div 1 (fp.fl_add 1 ehat) = πhat at hdiv hπ0 hπ1 ⊢
  obtain ⟨ϑ₇, h7, hsub⟩ := fp.model_sub 1 πhat
  have hπ2 : πhat ≤ 2 := hπ1.trans (by
    rw [div_le_iff₀ (by linarith)]
    linarith)
  have h1π : |1 - πhat| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
  have hϑ : |ϑ₇ * (1 - πhat)| ≤ fp.u := by
    rw [abs_mul]
    exact (mul_le_mul h7 h1π (abs_nonneg _) fp.u_nonneg).trans_eq (mul_one _)
  have hyabs : |y| = 1 := by
    rcases hy with h | h <;> simp [h]
  rw [hsub, show y * ((1 - πhat) * (1 + ϑ₇)) - y * (1 - Real.sigmoid (y * zhat)) =
    y * ((Real.sigmoid (y * zhat) - πhat) + ϑ₇ * (1 - πhat)) by ring, abs_mul, hyabs, one_mul]
  linarith [abs_add_le (Real.sigmoid (y * zhat) - πhat) (ϑ₇ * (1 - πhat)),
    abs_sub_le (Real.sigmoid (y * zhat)) (1 + ehat)⁻¹ πhat,
    abs_sub_comm (1 + ehat)⁻¹ (Real.sigmoid (y * zhat)), abs_sub_comm πhat (1 + ehat)⁻¹]

/-- Lemma A.3(ii) as the residual-kernel bound of Assumption 5.2: under the
hypotheses of `logisticKernelResidual_error_le` and `0 < u`,
`|fl(δ) - δ| ≤ C_δ * u * D_δ` with `C_δ = E_log(u, φ_exp) / u` and `D_δ = 1`,
for every `ẑ`. -/
theorem logisticKernelResidual_error_le_Ddelta (fp : FPModel) (y zhat ehat φexp : ℝ)
    (hy : y = -1 ∨ y = 1) (hu0 : 0 < fp.u) (hu : fp.u ≤ 1 / 3) (hφ : φexp < 1)
    (hexp : |ehat - Real.exp (-(y * zhat))| ≤ φexp * Real.exp (-(y * zhat))) :
    |logisticKernelResidual fp y ehat - logisticResidual y zhat| ≤
      Elog fp.u φexp / fp.u * fp.u * 1 := by
  rw [mul_one, div_mul_cancel₀ _ hu0.ne']
  exact logisticKernelResidual_error_le fp y zhat ehat φexp hy hu hφ hexp

/-- Lemma A.3(iii). Under the hypotheses of `logisticKernelResidual_error_le`,
let `stored` be the kernel result stored at unit roundoff `u_σ ≥ 0`,
`|stored - fl(δ)| ≤ u_σ |fl(δ)|` (a hypothesis). Then

  `|stored - δ| ≤ (1 + u_σ) E_log(u, φ_exp) + u_σ`. -/
theorem logisticStoredKernelResidual_error_le (fp : FPModel)
    (uσ y zhat ehat stored φexp : ℝ) (hy : y = -1 ∨ y = 1) (hu : fp.u ≤ 1 / 3)
    (huσ : 0 ≤ uσ) (hφ : φexp < 1)
    (hexp : |ehat - Real.exp (-(y * zhat))| ≤ φexp * Real.exp (-(y * zhat)))
    (hstore : |stored - logisticKernelResidual fp y ehat| ≤
      uσ * |logisticKernelResidual fp y ehat|) :
    |stored - logisticResidual y zhat| ≤ (1 + uσ) * Elog fp.u φexp + uσ := by
  have h := storedResidual_error_le _ _ stored _ 1 uσ huσ
    (logisticKernelResidual_error_le fp y zhat ehat φexp hy hu hφ hexp)
    (logisticResidual_abs_le_one_binary y hy zhat) hstore
  linarith

/-- Lemma A.3(iii) as the residual-kernel bound of Assumption 5.2: under the
hypotheses of `logisticStoredKernelResidual_error_le` and `0 < u_σ`,
`|stored - δ| ≤ C_δ * u_σ * D_δ` with
`C_δ = 1 + (1 + u_σ) E_log(u, φ_exp) / u_σ` and `D_δ = 1`, for every `ẑ`. -/
theorem logisticStoredKernelResidual_error_le_Ddelta (fp : FPModel)
    (uσ y zhat ehat stored φexp : ℝ) (hy : y = -1 ∨ y = 1) (hu : fp.u ≤ 1 / 3)
    (huσ : 0 < uσ) (hφ : φexp < 1)
    (hexp : |ehat - Real.exp (-(y * zhat))| ≤ φexp * Real.exp (-(y * zhat)))
    (hstore : |stored - logisticKernelResidual fp y ehat| ≤
      uσ * |logisticKernelResidual fp y ehat|) :
    |stored - logisticResidual y zhat| ≤
      (1 + (1 + uσ) * Elog fp.u φexp / uσ) * uσ * 1 := by
  refine (logisticStoredKernelResidual_error_le fp uσ y zhat ehat stored φexp hy hu huσ.le
    hφ hexp hstore).trans_eq ?_
  field_simp
  ring

end SStep.CASGD
