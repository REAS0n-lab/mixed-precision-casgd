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

For the logistic residual the file also bounds the rounding error of a kernel
that rounds two multiplications and one subtraction and evaluates the sigmoid
exactly (`logisticRoundedResidual_error_le`). This is not the kernel of
Lemma A.3(ii), which evaluates the exponential with a relative error `φ_exp`
and performs a rounded division. `ResidualKernel` proves Lemma A.3(ii) and
(iii) for that kernel.

`ResidualLipschitzModel` and `ResidualOperatingModel` bundle a residual with
these constants.
-/

namespace SStep.CASGD

open LeanFpAnalysis.FP

/-- A componentwise residual function together with a constant `L_σ ≥ 0` and a
proof that each component is `L_σ`-Lipschitz in the margin (the Lipschitz
condition of Assumption 5.2). -/
structure ResidualLipschitzModel (n : ℕ) where
  resid : Fin n → ℝ → ℝ
  Lsigma : ℝ
  Lsigma_nonneg : 0 ≤ Lsigma
  lipschitz : ∀ i z z', |resid i z - resid i z'| ≤ Lsigma * |z - z'|

/-- A `ResidualLipschitzModel` together with a constant `D_δ ≥ 0`, a set of
admissible margins `marginOK`, and a proof that `|δ| ≤ D_δ` on that set (the
bound `|δ| ≤ D_δ` of Assumption 5.2). The rounding bound of the residual kernel
is not part of the structure. -/
structure ResidualOperatingModel (n : ℕ) extends ResidualLipschitzModel n where
  Ddelta : ℝ
  Ddelta_nonneg : 0 ≤ Ddelta
  marginOK : Fin n → ℝ → Prop
  bounded : ∀ i r, marginOK i r → |resid i r| ≤ Ddelta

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

/-- Componentwise form of `leastSquaresResidual_lipschitz` for a vector of
labels. -/
theorem leastSquaresResidual_family_lipschitz {n : ℕ} (y : Fin n → ℝ) :
    ∀ i r r',
      |leastSquaresResidual (y i) r - leastSquaresResidual (y i) r'| ≤ 1 * |r - r'| :=
  fun i => leastSquaresResidual_lipschitz (y i)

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

/-- Vector form. If `e_resid` is the error of the rounded subtraction in each
component (`hround`) and every exact residual is bounded by `D_δ`, then
`|e_resid i| ≤ 1 * u * D_δ` for all `i`. This is the componentwise hypothesis
of `residual_source_bound` with `C_δ = 1`. -/
theorem leastSquaresResidual_rounding_error_bound {n : ℕ} (fp : FPModel)
    (y z e_resid : Fin n → ℝ) (Ddelta : ℝ)
    (hround : ∀ i, e_resid i =
      leastSquaresRoundedResidual fp (y i) (z i) - leastSquaresResidual (y i) (z i))
    (hres : ∀ i, |leastSquaresResidual (y i) (z i)| ≤ Ddelta) :
    ∀ i, |e_resid i| ≤ 1 * fp.u * Ddelta := by
  intro i
  rw [hround i]
  exact leastSquaresRoundedResidual_error_le_Ddelta fp (y i) (z i) Ddelta (hres i)

/-- The linear-regression residual as a `ResidualLipschitzModel` with
`L_σ = 1`. -/
def leastSquaresResidualModel {n : ℕ} (y : Fin n → ℝ) :
    ResidualLipschitzModel n where
  resid := fun i r => leastSquaresResidual (y i) r
  Lsigma := 1
  Lsigma_nonneg := by norm_num
  lipschitz := leastSquaresResidual_family_lipschitz y

/-- If `|r| ≤ R`, then `|y - r| ≤ |y| + R`. -/
theorem leastSquaresResidual_abs_le (y r R : ℝ) (hr : |r| ≤ R) :
    |leastSquaresResidual y r| ≤ |y| + R := by
  dsimp [leastSquaresResidual]
  exact le_trans (abs_sub y r) (by simpa [add_comm] using add_le_add_right hr |y|)

/-- If `|y_i| ≤ Ymax` for all `i` and `|r| ≤ R`, then `|y_i - r| ≤ Ymax + R`.
Assumption 5.2 states this constant as `D_δ = max|y_i| + max{R, z_max}`; the
variable `R` here is a bound on the margin and plays the role of
`max{R, z_max}`. -/
theorem leastSquaresResidual_family_abs_le {n : ℕ} (y : Fin n → ℝ)
    (Ymax R : ℝ) (hy : ∀ i, |y i| ≤ Ymax) :
    ∀ i r, |r| ≤ R → |leastSquaresResidual (y i) r| ≤ Ymax + R := by
  intro i r hr
  calc
    |leastSquaresResidual (y i) r| ≤ |y i| + R :=
      leastSquaresResidual_abs_le (y i) r R hr
    _ ≤ Ymax + R := by linarith [hy i]

/-- Rounding error of the linear-regression residual for labels `|y_i| ≤ Ymax`
and margins `|z_i| ≤ R`: `|e_resid i| ≤ 1 * u * (Ymax + R)`, that is,
`C_δ = 1` and `D_δ = Ymax + R`. -/
theorem leastSquaresResidual_rounding_error_bound_operating {n : ℕ} (fp : FPModel)
    (y z e_resid : Fin n → ℝ) (Ymax R : ℝ)
    (hy : ∀ i, |y i| ≤ Ymax) (hz : ∀ i, |z i| ≤ R)
    (hround : ∀ i, e_resid i =
      leastSquaresRoundedResidual fp (y i) (z i) - leastSquaresResidual (y i) (z i)) :
    ∀ i, |e_resid i| ≤ 1 * fp.u * (Ymax + R) :=
  leastSquaresResidual_rounding_error_bound fp y z e_resid (Ymax + R) hround
    (fun i => leastSquaresResidual_family_abs_le y Ymax R hy i (z i) (hz i))

/-- The linear-regression residual as a `ResidualOperatingModel` with
`D_δ = Ymax + R` on the margins `|r| ≤ R`. -/
def leastSquaresResidualOperatingModel {n : ℕ} (y : Fin n → ℝ)
    (Ymax R : ℝ) (hYmax0 : 0 ≤ Ymax) (hR0 : 0 ≤ R)
    (hy : ∀ i, |y i| ≤ Ymax) : ResidualOperatingModel n where
  toResidualLipschitzModel := leastSquaresResidualModel y
  Ddelta := Ymax + R
  Ddelta_nonneg := add_nonneg hYmax0 hR0
  marginOK := fun _ r => |r| ≤ R
  bounded := leastSquaresResidual_family_abs_le y Ymax R hy

/-- Alias of `leastSquaresResidual` under the paper's name for the loss. -/
def linearRegressionResidual := leastSquaresResidual

/-- Restatement of `leastSquaresResidual_lipschitz` for
`linearRegressionResidual`. -/
theorem linearRegressionResidual_lipschitz (y : ℝ) :
    ∀ r r', |linearRegressionResidual y r - linearRegressionResidual y r'| ≤ 1 * |r - r'| :=
  leastSquaresResidual_lipschitz y

/-- Alias of `leastSquaresResidualModel`. -/
def linearRegressionResidualModel {n : ℕ} (y : Fin n → ℝ) :
    ResidualLipschitzModel n :=
  leastSquaresResidualModel y

/-- Alias of `leastSquaresResidualOperatingModel`. -/
def linearRegressionResidualOperatingModel {n : ℕ} (y : Fin n → ℝ)
    (Ymax R : ℝ) (hYmax0 : 0 ≤ Ymax) (hR0 : 0 ≤ R)
    (hy : ∀ i, |y i| ≤ Ymax) : ResidualOperatingModel n :=
  leastSquaresResidualOperatingModel y Ymax R hYmax0 hR0 hy

/-! ## Logistic regression -/

/-- Residual of logistic regression, `δ(r, y) = y (1 - sigmoid(y r))`, written
in Section 3.1 as `y / (1 + exp(y r))`. -/
noncomputable def logisticResidual (y r : ℝ) : ℝ :=
  y * (1 - Real.sigmoid (y * r))

/-- A rounded logistic residual kernel: the two multiplications by `y` and the
subtraction from `1` are rounded, and the sigmoid is evaluated exactly. It
differs from the kernel of Lemma A.3(ii), which computes
`y (1 - 1/(1 + exp(-y z)))` with a rounded exponential and a rounded
division. -/
noncomputable def logisticRoundedResidual (fp : FPModel) (y r : ℝ) : ℝ :=
  fp.fl_mul y (fp.fl_sub 1 (Real.sigmoid (fp.fl_mul y r)))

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

/-- Rounding error of `logisticRoundedResidual`. For `|y| ≤ 1`, `|r| ≤ R`, and
`u ≤ 1`,

  `|fl(δ) - δ| ≤ (3 + R/4) u`,

that is, the residual-kernel bound of Assumption 5.2 with `C_δ = 3 + R/4`,
`D_δ = 1`, and `u_σ = fp.u`. The bound holds for the kernel with an exact
sigmoid defined above. It does not cover a rounded exponential or a rounded
division and is not the bound of Lemma A.3(ii), Eq. (23). -/
theorem logisticRoundedResidual_error_le (fp : FPModel) (y r R : ℝ)
    (hy : |y| ≤ 1) (hr : |r| ≤ R) (hu : fp.u ≤ 1) :
    |logisticRoundedResidual fp y r - logisticResidual y r| ≤
      (3 + R / 4) * fp.u * 1 := by
  rcases fp.model_mul y r with ⟨δm, hδm, hmul_arg⟩
  rcases fp.model_sub 1 (Real.sigmoid (fp.fl_mul y r)) with ⟨δs, hδs, hsub⟩
  rcases fp.model_mul y (fp.fl_sub 1 (Real.sigmoid (fp.fl_mul y r))) with
    ⟨δo, hδo, hmul_out⟩
  let t : ℝ := y * r
  let that : ℝ := fp.fl_mul y r
  let shat : ℝ := Real.sigmoid that
  let a : ℝ := 1 - Real.sigmoid t
  let ahat : ℝ := fp.fl_sub 1 shat
  have hthat : that = t * (1 + δm) := by
    simpa [that, t] using hmul_arg
  have hahat : ahat = (1 - shat) * (1 + δs) := by
    simpa [ahat, shat] using hsub
  have hout :
      logisticRoundedResidual fp y r = (y * ahat) * (1 + δo) := by
    simpa [logisticRoundedResidual, ahat, shat] using hmul_out
  have hsig_abs : |1 - shat| ≤ 1 := by
    have h0 : 0 ≤ shat := Real.sigmoid_nonneg _
    have h1 : shat ≤ 1 := Real.sigmoid_le_one _
    have hterm0 : 0 ≤ 1 - shat := by linarith
    rw [abs_of_nonneg hterm0]
    linarith
  have hδs_abs : |1 + δs| ≤ 1 + fp.u := by
    calc
      |1 + δs| ≤ |(1 : ℝ)| + |δs| := abs_add_le _ _
      _ = 1 + |δs| := by norm_num
      _ ≤ 1 + fp.u := by simpa [add_comm] using add_le_add_left hδs 1
  have hahat_abs : |ahat| ≤ 1 + fp.u := by
    calc
      |ahat| = |(1 - shat) * (1 + δs)| := by rw [hahat]
      _ = |1 - shat| * |1 + δs| := abs_mul _ _
      _ ≤ 1 * (1 + fp.u) := by
            exact mul_le_mul hsig_abs hδs_abs (abs_nonneg _) (by norm_num)
      _ = 1 + fp.u := by ring
  have harg_abs : |t - that| ≤ fp.u * R := by
    calc
      |t - that| = |-(t * δm)| := by
        rw [hthat]
        ring_nf
      _ = |t| * |δm| := by rw [abs_neg, abs_mul]
      _ ≤ |t| * fp.u := mul_le_mul_of_nonneg_left hδm (abs_nonneg _)
      _ ≤ R * fp.u := by
            have ht_abs : |t| ≤ R := by
              calc
                |t| = |y| * |r| := by
                  change |y * r| = |y| * |r|
                  rw [abs_mul]
                _ ≤ 1 * R := mul_le_mul hy hr (abs_nonneg _) (by linarith)
                _ = R := by ring
            exact mul_le_mul_of_nonneg_right ht_abs fp.u_nonneg
      _ = fp.u * R := by ring
  have hsig_diff : |Real.sigmoid t - shat| ≤ (1 / 4 : ℝ) * (fp.u * R) := by
    calc
      |Real.sigmoid t - shat| ≤ (1 / 4 : ℝ) * |t - that| := by
        simpa [shat, abs_sub_comm] using sigmoid_lipschitz_abs t that
      _ ≤ (1 / 4 : ℝ) * (fp.u * R) := by
        exact mul_le_mul_of_nonneg_left harg_abs (by norm_num)
  have hahat_err : |ahat - a| ≤ (1 / 4 : ℝ) * (fp.u * R) + fp.u := by
    calc
      |ahat - a|
          = |(Real.sigmoid t - shat) + δs * (1 - shat)| := by
              rw [hahat]
              dsimp [a]
              congr 1
              ring
      _ ≤ |Real.sigmoid t - shat| + |δs * (1 - shat)| := abs_add_le _ _
      _ = |Real.sigmoid t - shat| + |δs| * |1 - shat| := by rw [abs_mul]
      _ ≤ (1 / 4 : ℝ) * (fp.u * R) + fp.u * 1 := by
            exact add_le_add hsig_diff
              (mul_le_mul hδs hsig_abs (abs_nonneg _) fp.u_nonneg)
      _ = (1 / 4 : ℝ) * (fp.u * R) + fp.u := by ring
  have hround_split :
      |logisticRoundedResidual fp y r - logisticResidual y r| ≤
        fp.u * (1 + fp.u) + ((1 / 4 : ℝ) * (fp.u * R) + fp.u) := by
    calc
      |logisticRoundedResidual fp y r - logisticResidual y r|
          = |(y * ahat) * (1 + δo) - y * a| := by
              rw [hout]
              dsimp [logisticResidual, a, t]
      _ = |y * ahat * δo + y * (ahat - a)| := by ring_nf
      _ ≤ |y * ahat * δo| + |y * (ahat - a)| := abs_add_le _ _
      _ = |y| * |ahat| * |δo| + |y| * |ahat - a| := by
            rw [abs_mul, abs_mul, abs_mul]
      _ ≤ 1 * (1 + fp.u) * fp.u + 1 * |ahat - a| := by
            have hyahat : |y| * |ahat| ≤ 1 * (1 + fp.u) :=
              mul_le_mul hy hahat_abs (abs_nonneg _) (by norm_num)
            have hleft : |y| * |ahat| * |δo| ≤ 1 * (1 + fp.u) * fp.u :=
              mul_le_mul hyahat hδo (abs_nonneg _) (by nlinarith [fp.u_nonneg])
            have hright := mul_le_mul_of_nonneg_right hy (abs_nonneg (ahat - a))
            linarith
      _ ≤ fp.u * (1 + fp.u) + ((1 / 4 : ℝ) * (fp.u * R) + fp.u) := by
            nlinarith [hahat_err]
  calc
    |logisticRoundedResidual fp y r - logisticResidual y r|
        ≤ fp.u * (1 + fp.u) + ((1 / 4 : ℝ) * (fp.u * R) + fp.u) := hround_split
    _ ≤ (3 + R / 4) * fp.u * 1 := by
          nlinarith [fp.u_nonneg, hu]

/-- Vector form of `logisticRoundedResidual_error_le` for labels `|y_i| ≤ 1`
and margins `|z_i| ≤ R`. -/
theorem logisticResidual_rounding_error_bound_operating {n : ℕ} (fp : FPModel)
    (y z e_resid : Fin n → ℝ) (R : ℝ)
    (hy : ∀ i, |y i| ≤ 1) (hz : ∀ i, |z i| ≤ R) (hu : fp.u ≤ 1)
    (hround : ∀ i, e_resid i =
      logisticRoundedResidual fp (y i) (z i) - logisticResidual (y i) (z i)) :
    ∀ i, |e_resid i| ≤ (3 + R / 4) * fp.u * 1 := by
  intro i
  rw [hround i]
  exact logisticRoundedResidual_error_le fp (y i) (z i) R (hy i) (hz i) hu

/-- Componentwise form of `logisticResidual_lipschitz` for labels with
`|y_i| ≤ 1`. -/
theorem logisticResidual_family_lipschitz {n : ℕ} (y : Fin n → ℝ)
    (hy : ∀ i, |y i| ≤ 1) :
    ∀ i r r',
      |logisticResidual (y i) r - logisticResidual (y i) r'| ≤
        (1 / 4 : ℝ) * |r - r'| :=
  fun i => logisticResidual_lipschitz (y i) (hy i)

/-- Componentwise form of `logisticResidual_lipschitz_binary` for labels
`y_i ∈ {-1, +1}`. -/
theorem logisticResidual_family_lipschitz_binary {n : ℕ} (y : Fin n → ℝ)
    (hy : ∀ i, y i = -1 ∨ y i = 1) :
    ∀ i r r',
      |logisticResidual (y i) r - logisticResidual (y i) r'| ≤
        (1 / 4 : ℝ) * |r - r'| :=
  fun i => logisticResidual_lipschitz_binary (y i) (hy i)

/-- The logistic residual as a `ResidualLipschitzModel` with `L_σ = 1/4`, for
labels with `|y_i| ≤ 1`. -/
noncomputable def logisticResidualModel {n : ℕ} (y : Fin n → ℝ)
    (hy : ∀ i, |y i| ≤ 1) : ResidualLipschitzModel n where
  resid := fun i r => logisticResidual (y i) r
  Lsigma := 1 / 4
  Lsigma_nonneg := by norm_num
  lipschitz := logisticResidual_family_lipschitz y hy

/-- The logistic residual as a `ResidualOperatingModel` with `D_δ = 1` on all
margins, for labels with `|y_i| ≤ 1`. -/
noncomputable def logisticResidualOperatingModel {n : ℕ} (y : Fin n → ℝ)
    (hy : ∀ i, |y i| ≤ 1) : ResidualOperatingModel n where
  toResidualLipschitzModel := logisticResidualModel y hy
  Ddelta := 1
  Ddelta_nonneg := by norm_num
  marginOK := fun _ _ => True
  bounded := by
    intro i r _
    exact logisticResidual_abs_le_one (y i) (hy i) r

/-- The logistic residual as a `ResidualLipschitzModel` with `L_σ = 1/4`, for
labels `y_i ∈ {-1, +1}`. -/
noncomputable def logisticBinaryResidualModel {n : ℕ} (y : Fin n → ℝ)
    (hy : ∀ i, y i = -1 ∨ y i = 1) : ResidualLipschitzModel n :=
  logisticResidualModel y (fun i => by
    rcases hy i with hi | hi <;> simp [hi])

/-- The logistic residual as a `ResidualOperatingModel` with `D_δ = 1` on all
margins, for labels `y_i ∈ {-1, +1}`. -/
noncomputable def logisticBinaryResidualOperatingModel {n : ℕ} (y : Fin n → ℝ)
    (hy : ∀ i, y i = -1 ∨ y i = 1) : ResidualOperatingModel n :=
  logisticResidualOperatingModel y (fun i => by
    rcases hy i with hi | hi <;> simp [hi])

end SStep.CASGD
