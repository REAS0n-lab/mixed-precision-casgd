-- SStep/CASGD/Losses.lean

import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.Calculus.MeanValue
import LeanFpAnalysis.FP.Model

/-!
# Residual functions of linear and logistic regression

Assumption 5.2 requires the residual `δ(r, y) = -∂L/∂r` to be `L_σ`-Lipschitz
in the margin `r` and bounded by `D_δ` on the margin range of the analysis, and
the residual kernel to satisfy `|fl(δ) - δ| ≤ C_δ u_σ D_δ` per component. This
file proves these properties for the two losses that satisfy Assumption 5.2.

* Linear regression, `δ(r, y) = y - r`: `L_σ = 1`; `D_δ = Ymax + R` for labels
  `|y_i| ≤ Ymax` and margins `|r| ≤ R`; `C_δ = 1` for one rounded subtraction
  (Lemma A.3(i)).
* Logistic regression, `δ(r, y) = y (1 - sigmoid(y r))`: `L_σ = 1/4` and
  `D_δ = 1` for labels with `|y| ≤ 1`, in particular `y ∈ {-1, +1}`.

`ResidualKernel` proves Lemma A.3 for the residual kernels, including the
logistic kernel of Eq. (23).
-/

namespace SStep.CASGD

open LeanFpAnalysis.FP

/-! ## Linear regression -/

/-- Residual of linear regression with the squared loss, `δ(r, y) = y - r`
(Section 3.1). -/
def leastSquaresResidual (y r : ℝ) : ℝ := y - r

/-- The residual `y - r` computed with one rounded subtraction. -/
noncomputable def leastSquaresRoundedResidual (fp : FPModel) (y r : ℝ) : ℝ :=
  fp.fl_sub y r

/-- The linear-regression residual is `1`-Lipschitz in the margin: `L_σ = 1`
in Assumption 5.2. -/
theorem leastSquaresResidual_lipschitz (y : ℝ) :
    ∀ r r', |leastSquaresResidual y r - leastSquaresResidual y r'| ≤ 1 * |r - r'| := by
  intro r r'
  dsimp [leastSquaresResidual]
  rw [show y - r - (y - r') = r' - r by ring]
  simp [abs_sub_comm]

/-- One rounded subtraction gives `|fl(δ) - δ| ≤ u |δ|` (Lemma A.3(i)). The
operands `y` and `r` enter the subtraction without conversion, which is the
first case of Lemma A.3(i). -/
theorem leastSquaresRoundedResidual_error_le (fp : FPModel) (y r : ℝ) :
    |leastSquaresRoundedResidual fp y r - leastSquaresResidual y r| ≤
      fp.u * |leastSquaresResidual y r| := by
  rcases fp.model_sub y r with ⟨δ, hδ, hfl⟩
  dsimp [leastSquaresRoundedResidual, leastSquaresResidual]
  rw [hfl]
  calc
    |(y - r) * (1 + δ) - (y - r)| = |(y - r) * δ| := by ring_nf
    _ = |y - r| * |δ| := abs_mul _ _
    _ ≤ |y - r| * fp.u := mul_le_mul_of_nonneg_left hδ (abs_nonneg _)
    _ = fp.u * |y - r| := by ring

/-- If `|δ| ≤ D_δ`, then `|fl(δ) - δ| ≤ 1 * u * D_δ`. This is the
residual-kernel bound of Assumption 5.2 with `C_δ = 1` and `u_σ = fp.u`
(Lemma A.3(i)). -/
theorem leastSquaresRoundedResidual_error_le_Ddelta (fp : FPModel) (y r Ddelta : ℝ)
    (hres : |leastSquaresResidual y r| ≤ Ddelta) :
    |leastSquaresRoundedResidual fp y r - leastSquaresResidual y r| ≤
      1 * fp.u * Ddelta := by
  calc
    |leastSquaresRoundedResidual fp y r - leastSquaresResidual y r| ≤
        fp.u * |leastSquaresResidual y r| :=
      leastSquaresRoundedResidual_error_le fp y r
    _ ≤ fp.u * Ddelta := mul_le_mul_of_nonneg_left hres fp.u_nonneg
    _ = 1 * fp.u * Ddelta := by ring

/-- If `|r| ≤ R`, then `|y - r| ≤ |y| + R`. -/
theorem leastSquaresResidual_abs_le (y r R : ℝ) (hr : |r| ≤ R) :
    |leastSquaresResidual y r| ≤ |y| + R := by
  dsimp [leastSquaresResidual]
  exact le_trans (abs_sub y r) (by simpa [add_comm] using add_le_add_right hr |y|)

/-! ## Logistic regression -/

/-- Residual of logistic regression, `δ(r, y) = y (1 - sigmoid(y r))`, written
in Section 3.1 as `y / (1 + exp(y r))`. -/
noncomputable def logisticResidual (y r : ℝ) : ℝ :=
  y * (1 - Real.sigmoid (y * r))

/-- The sigmoid is `1/4`-Lipschitz on `ℝ`. -/
noncomputable def sigmoidLipschitz :
    LipschitzWith ((1 / 4 : ℝ).toNNReal) Real.sigmoid := by
  apply lipschitzWith_of_nnnorm_deriv_le differentiable_sigmoid
  intro x
  rw [← NNReal.coe_le_coe]
  rw [coe_nnnorm, Real.coe_toNNReal _ (by norm_num : (0 : ℝ) ≤ 1 / 4)]
  rw [Real.deriv_sigmoid]
  have h0 : 0 ≤ Real.sigmoid x := Real.sigmoid_nonneg x
  have h1 : Real.sigmoid x ≤ 1 := Real.sigmoid_le_one x
  have hp0 : 0 ≤ Real.sigmoid x * (1 - Real.sigmoid x) :=
    mul_nonneg h0 (sub_nonneg.mpr h1)
  rw [Real.norm_of_nonneg hp0]
  have hsq : 0 ≤ (2 * Real.sigmoid x - 1) ^ 2 := sq_nonneg _
  nlinarith

/-- `|sigmoid z - sigmoid z'| ≤ (1/4) |z - z'|`. -/
theorem sigmoid_lipschitz_abs (z z' : ℝ) :
    |Real.sigmoid z - Real.sigmoid z'| ≤ (1 / 4 : ℝ) * |z - z'| := by
  have h := sigmoidLipschitz.norm_sub_le z z'
  simpa [Real.norm_eq_abs, Real.coe_toNNReal _ (by norm_num : (0 : ℝ) ≤ 1 / 4)] using h

/-- The logistic residual is `1/4`-Lipschitz in the margin for a label with
`|y| ≤ 1`: `L_σ = 1/4` in Assumption 5.2.
`logisticResidual_lipschitz_binary` is the case `y ∈ {-1, +1}`. -/
theorem logisticResidual_lipschitz (y : ℝ) (hy : |y| ≤ 1) :
    ∀ r r', |logisticResidual y r - logisticResidual y r'| ≤
      (1 / 4 : ℝ) * |r - r'| := by
  intro r r'
  have hs := sigmoid_lipschitz_abs (y * r) (y * r')
  have heq :
      |logisticResidual y r - logisticResidual y r'|
        = |y| * |Real.sigmoid (y * r) - Real.sigmoid (y * r')| := by
    dsimp [logisticResidual]
    rw [show y * (1 - Real.sigmoid (y * r)) - y * (1 - Real.sigmoid (y * r'))
        = -y * (Real.sigmoid (y * r) - Real.sigmoid (y * r')) by ring]
    rw [abs_mul, abs_neg]
  have hyabs : |y * r - y * r'| = |y| * |r - r'| := by
    rw [show y * r - y * r' = y * (r - r') by ring, abs_mul]
  calc
    |logisticResidual y r - logisticResidual y r'|
        = |y| * |Real.sigmoid (y * r) - Real.sigmoid (y * r')| := heq
    _ ≤ |y| * ((1 / 4 : ℝ) * |y * r - y * r'|) :=
        mul_le_mul_of_nonneg_left hs (abs_nonneg y)
    _ = (1 / 4 : ℝ) * (|y| * |y|) * |r - r'| := by
        rw [hyabs]
        ring
    _ ≤ (1 / 4 : ℝ) * |r - r'| := by
        have hy2 : |y| * |y| ≤ 1 := by nlinarith [hy, abs_nonneg y]
        nlinarith [abs_nonneg (r - r')]

/-- The logistic residual is `1/4`-Lipschitz in the margin for a label
`y ∈ {-1, +1}`, the labels of logistic regression in Section 3.1. -/
theorem logisticResidual_lipschitz_binary (y : ℝ) (hy : y = -1 ∨ y = 1) :
    ∀ r r', |logisticResidual y r - logisticResidual y r'| ≤
      (1 / 4 : ℝ) * |r - r'| := by
  have hyabs : |y| ≤ 1 := by
    rcases hy with hy | hy <;> simp [hy]
  exact logisticResidual_lipschitz y hyabs

/-- `|δ| ≤ 1` for the logistic residual with `|y| ≤ 1`: `D_δ = 1` in
Assumption 5.2. -/
theorem logisticResidual_abs_le_one (y : ℝ) (hy : |y| ≤ 1) (r : ℝ) :
    |logisticResidual y r| ≤ 1 := by
  dsimp [logisticResidual]
  have hsig0 : 0 ≤ Real.sigmoid (y * r) := Real.sigmoid_nonneg _
  have hsig1 : Real.sigmoid (y * r) ≤ 1 := Real.sigmoid_le_one _
  have hterm0 : 0 ≤ 1 - Real.sigmoid (y * r) := by linarith
  have hterm1 : |1 - Real.sigmoid (y * r)| ≤ 1 := by
    rw [abs_of_nonneg hterm0]
    linarith
  rw [abs_mul]
  nlinarith [abs_nonneg y]

/-- `|δ| ≤ 1` for the logistic residual with `y ∈ {-1, +1}`. -/
theorem logisticResidual_abs_le_one_binary (y : ℝ) (hy : y = -1 ∨ y = 1) (r : ℝ) :
    |logisticResidual y r| ≤ 1 := by
  have hyabs : |y| ≤ 1 := by
    rcases hy with hy | hy <;> simp [hy]
  exact logisticResidual_abs_le_one y hyabs r

end SStep.CASGD
