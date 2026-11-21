-- SStep/CASGD/FirstOrder.lean

import SStep.CASGD.LocalModel

/-!
# First-order expansion of `ρ_block` and the grouping of Corollary 5.7

Real algebra on the scalars of `LocalBudget`.

* `le_gammaQ`, `gammaQ_nonneg`: `q u ≤ γ_q^{(u)}` and `0 ≤ γ_q^{(u)}` when
  `0 ≤ u` and `q u < 1` (Eq. (1)).
* `LocalBudget.E_uA`, ..., `LocalBudget.E_ux`: the nine rows of Eq. (12), and
  `LocalBudget.firstOrderSum`, their sum `∑_* E_*`.
* `LocalBudget.ρblock_sub_firstOrderSum_nonneg`: the remainder
  `R^{(2)}_mix = ρ_block - ∑_* E_*` of Eq. (12) is nonnegative, for the
  correction coefficients of Theorem 5.6 (`CorrectionCoeffs.paper`) and
  first-order kernel factors `φ_*^{(1)} ≤ φ_*`. This is the last sentence of
  the paragraph "First-order expansion" of Appendix A.1.
* `LocalBudget.E_r`, `E_G`, `E_inner`, `E_σ`, `E_step`: the five groups of
  Eq. (14).
* `LocalBudget.firstOrderSum_le_grouped`: Eq. (13) of Corollary 5.7,
  `∑_* E_* ≤ E_step + E_r + E_G + E_inner + E_σ`, at a common unit roundoff.

The first-order kernel factors `φ_r^{(1)}`, `φ_G^{(1)}`, `φ_g^{(1)}` are free
real parameters; their relation to the kernel factors of Eq. (2) enters only
through the hypotheses of the two theorems.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-- `q u ≤ γ_q^{(u)}` for `0 ≤ u` and `q u < 1` (Eq. (1)): the factor `γ_q^{(u)}`
majorizes its first-order part, as used in the proof of Corollary 5.7. -/
theorem le_gammaQ (q : ℕ) {u : ℝ} (hu : 0 ≤ u) (hq : (q : ℝ) * u < 1) :
    (q : ℝ) * u ≤ gammaQ q u := by
  have h0 : 0 ≤ (q : ℝ) * u := mul_nonneg (Nat.cast_nonneg q) hu
  unfold gammaQ
  rw [le_div_iff₀ (by linarith)]
  linarith [mul_nonneg h0 h0]

/-- `0 ≤ γ_q^{(u)}` for `0 ≤ u` and `q u < 1` (Eq. (1)). -/
theorem gammaQ_nonneg (q : ℕ) {u : ℝ} (hu : 0 ≤ u) (hq : (q : ℝ) * u < 1) :
    0 ≤ gammaQ q u :=
  (mul_nonneg (Nat.cast_nonneg q) hu).trans (le_gammaQ q hu hq)

namespace LocalBudget

variable (B : LocalBudget)

/-! ## The nine rows of Eq. (12) -/

/-- `E_{u_A} = α ‖Y‖₂ K_s L_σ u_A T_r + 2 α² ‖Y‖₂ K_s L_σ u_A T_G + α u_A T_g`
(Eq. (12)). -/
def E_uA : ℝ :=
  B.α * B.normY * B.Ks * B.Lσ * B.uA * B.Tr
    + 2 * B.α ^ 2 * B.normY * B.Ks * B.Lσ * B.uA * B.TG + B.α * B.uA * B.Tg

/-- `E_{u_r} = α ‖Y‖₂ K_s L_σ φ_r^{(1)} T_r` (Eq. (12)). -/
def E_ur (φr1 : ℝ) : ℝ := B.α * B.normY * B.Ks * B.Lσ * φr1 * B.Tr

/-- `E_{u_{AR,r}} = α ‖Y‖₂ K_s L_σ κ_{AR,r} T_r` (Eq. (12)). -/
def E_uARr : ℝ := B.α * B.normY * B.Ks * B.Lσ * B.κr * B.Tr

/-- `E_{u_G} = α² ‖Y‖₂ K_s L_σ φ_G^{(1)} T_G` (Eq. (12)). -/
def E_uG (φG1 : ℝ) : ℝ := B.α ^ 2 * B.normY * B.Ks * B.Lσ * φG1 * B.TG

/-- `E_{u_{AR,G}} = α² ‖Y‖₂ K_s L_σ κ_{AR,G} T_G` (Eq. (12)). -/
def E_uARG : ℝ := B.α ^ 2 * B.normY * B.Ks * B.Lσ * B.κG * B.TG

/-- `E_{u_c} = α ‖Y‖₂ K_s L_σ u_c T_r + 2 α² ‖Y‖₂ K_s L_σ u_c T_G
+ α² ‖Y‖₂ K_s L_σ u_c T_c` (Eq. (12)), for the unit roundoff `uc` of the
correction. -/
def E_uc (uc : ℝ) : ℝ :=
  B.α * B.normY * B.Ks * B.Lσ * uc * B.Tr
    + 2 * B.α ^ 2 * B.normY * B.Ks * B.Lσ * uc * B.TG
    + B.α ^ 2 * B.normY * B.Ks * B.Lσ * uc * B.Tc

/-- `E_{u_σ} = α ‖Y‖₂ K_s C_δ u_σ D_δ √(sb)` (Eq. (12)). -/
noncomputable def E_uσ : ℝ :=
  B.α * B.normY * B.Ks * B.Cδ * B.uσ * B.Dδ * Real.sqrt ((B.s * B.b : ℕ) : ℝ)

/-- `E_{u_g} = α φ_g^{(1)} T_g` (Eq. (12)). -/
def E_ug (φg1 : ℝ) : ℝ := B.α * φg1 * B.Tg

/-- `E_{u_x} = u_x (‖x⁽ˢ⁾‖₂ + α ‖Yᵀ d‖₂)` (Eq. (12)). -/
def E_ux : ℝ := B.ux * (B.normXs + B.α * B.normYtd)

/-- `∑_* E_*`, the sum of the nine rows of Eq. (12), for the unit roundoff `uc`
of the correction and the first-order kernel factors `φ_r^{(1)}`, `φ_G^{(1)}`,
`φ_g^{(1)}`. -/
noncomputable def firstOrderSum (uc φr1 φG1 φg1 : ℝ) : ℝ :=
  B.E_uA + B.E_ur φr1 + B.E_uARr + B.E_uG φG1 + B.E_uARG + B.E_uc uc + B.E_uσ
    + B.E_ug φg1 + B.E_ux

/-- **First-order expansion** (Eq. (12)): `ρ_block = ∑_* E_* + R^{(2)}_mix` with
`R^{(2)}_mix = ρ_block - ∑_* E_* ≥ 0`; equivalently `∑_* E_* ≤ ρ_block`.

Hypotheses: the coefficients of `KernelParams` are nonnegative; the correction
coefficients are those of Theorem 5.6 for a unit roundoff `0 ≤ u_c` with
`(s - 1) b u_c < 1`; `α`, `K_s`, `‖H_L‖₂`, `‖Y‖₂`, `β_Y`, `T_r`, `T_G`, `T_c`,
`T_g`, and `‖Yᵀ d‖₂` are nonnegative; `τ < 1`; and the first-order kernel
factors satisfy `φ_r^{(1)} ≤ φ_r`, `φ_G^{(1)} ≤ φ_G`, `φ_g^{(1)} ≤ φ_g`.

The proof follows Appendix A.1: `θ_r ≥ u_A + φ_r + κ_{AR,r}`,
`θ_G ≥ 2 u_A + φ_G + κ_{AR,G}`, `θ_g ≥ u_A + φ_g`,
`B_c ≥ u_c T_r + 2 α u_c T_G + α u_c T_c`, `A_out ≥ α ‖Y‖₂`,
`B_x ≥ u_x (‖x⁽ˢ⁾‖₂ + α ‖Yᵀ d‖₂)`, and `1 / (1 - τ) ≥ 1` because `0 ≤ τ < 1`. -/
theorem ρblock_sub_firstOrderSum_nonneg {uc φr1 φG1 φg1 : ℝ}
    (hR : B.toKernelParams.Nonneg)
    (hcorr : B.corr = CorrectionCoeffs.paper B.s B.b uc)
    (huc : 0 ≤ uc) (hγc : (((B.s - 1) * B.b : ℕ) : ℝ) * uc < 1)
    (hα : 0 ≤ B.α) (hKs : 0 ≤ B.Ks) (hHL : 0 ≤ B.normHL) (hY : 0 ≤ B.normY)
    (hβY : 0 ≤ B.βY) (hTr : 0 ≤ B.Tr) (hTG : 0 ≤ B.TG) (hTc : 0 ≤ B.Tc)
    (hTg : 0 ≤ B.Tg) (hYtd : 0 ≤ B.normYtd) (hτ : B.τ < 1)
    (hφr : φr1 ≤ B.φr) (hφG : φG1 ≤ B.φG) (hφg : φg1 ≤ B.φg) :
    0 ≤ B.ρblock - B.firstOrderSum uc φr1 φG1 φg1 := by
  have huA := hR.uA
  have hux := hR.ux
  -- Per-source factors of Eq. (8).
  have hθr : B.uA + B.φr + B.κr ≤ B.θr := by
    unfold KernelParams.θr
    linarith [mul_nonneg huA hR.φr, mul_nonneg (add_nonneg huA hR.φr) hR.κr,
      mul_nonneg (mul_nonneg huA hR.φr) hR.κr]
  have hθG : 2 * B.uA + B.φG + B.κG ≤ B.θG := by
    have h1 : 1 + 2 * B.uA ≤ (1 + B.uA) ^ 2 := by linarith [sq_nonneg B.uA]
    have h2 : 1 + B.φG + B.κG ≤ (1 + B.φG) * (1 + B.κG) := by
      linarith [mul_nonneg hR.φG hR.κG]
    have h3 := mul_le_mul h1 h2 (by linarith [hR.φG, hR.κG]) (sq_nonneg (1 + B.uA))
    unfold KernelParams.θG
    linarith [mul_nonneg huA (add_nonneg hR.φG hR.κG)]
  have hθg : B.uA + B.φg ≤ B.θg := by
    unfold KernelParams.θg
    linarith [mul_nonneg huA hR.φg]
  have hθr0 : 0 ≤ B.θr := by linarith [hR.φr, hR.κr]
  have hθG0 : 0 ≤ B.θG := by linarith [hR.φG, hR.κG]
  have hθg0 : 0 ≤ B.θg := by linarith [hR.φg]
  have hψ : 0 ≤ B.ψc := add_nonneg hR.aG (mul_nonneg hR.ac (Nat.cast_nonneg _))
  -- Correction coefficients of Theorem 5.6.
  have har : B.corr.ar = uc := by rw [hcorr]; rfl
  have haG : 2 * uc ≤ B.corr.aG := by
    rw [hcorr]
    simp only [CorrectionCoeffs.paper]
    linarith [sq_nonneg uc]
  have hac : uc ≤ B.corr.ac := by
    have hγ := gammaQ_nonneg ((B.s - 1) * B.b) huc hγc
    have h1 : 1 ≤ (1 + gammaQ ((B.s - 1) * B.b) uc) * (1 + uc) ^ 2 := by
      linarith [mul_nonneg hγ (sq_nonneg (1 + uc)), sq_nonneg uc, huc]
    rw [hcorr]
    simp only [CorrectionCoeffs.paper]
    linarith [mul_le_mul_of_nonneg_left h1 huc]
  -- Budgets of Eq. (9).
  have hBr : (B.uA + φr1 + B.κr) * B.Tr ≤ B.Br :=
    mul_le_mul_of_nonneg_right (by linarith) hTr
  have hBG : B.α * (2 * B.uA + φG1 + B.κG) * B.TG ≤ B.BG :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (by linarith) hα) hTG
  have hBc : uc * B.Tr + B.α * (2 * uc) * B.TG + B.α * uc * B.Tc ≤ B.Bc := by
    have h1 : uc * B.Tr ≤ B.corr.ar * (1 + B.θr) * B.Tr := by
      rw [har]
      exact mul_le_mul_of_nonneg_right (by linarith [mul_nonneg huc hθr0]) hTr
    have h2 : B.α * (2 * uc) * B.TG ≤ B.α * (B.corr.aG + B.ψc * B.θG) * B.TG :=
      mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (by linarith [mul_nonneg hψ hθG0]) hα) hTG
    have h3 : B.α * uc * B.Tc ≤ B.α * B.corr.ac * B.Tc :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hac hα) hTc
    unfold Bc
    linarith
  have hBr0 : 0 ≤ B.Br := mul_nonneg hθr0 hTr
  have hBG0 : 0 ≤ B.BG := mul_nonneg (mul_nonneg hα hθG0) hTG
  have hBc0 : 0 ≤ B.Bc :=
    add_nonneg
      (add_nonneg (mul_nonneg (mul_nonneg hR.ar (by linarith)) hTr)
        (mul_nonneg (mul_nonneg hα (add_nonneg hR.aG (mul_nonneg hψ hθG0))) hTG))
      (mul_nonneg (mul_nonneg hα hR.ac) hTc)
  have hBσ0 : 0 ≤ B.Bσ :=
    mul_nonneg (mul_nonneg (mul_nonneg hR.Cδ hR.uσ) hR.Dδ) (Real.sqrt_nonneg _)
  have hBg : (B.uA + φg1) * B.Tg ≤ B.Bg := mul_le_mul_of_nonneg_right (by linarith) hTg
  have hBg0 : 0 ≤ B.Bg := mul_nonneg hθg0 hTg
  -- `Q`, `τ`, and the residual-history bound of Eq. (10).
  have hQ : B.Lσ * ((B.uA + φr1 + B.κr) * B.Tr + B.α * (2 * B.uA + φG1 + B.κG) * B.TG
      + (uc * B.Tr + B.α * (2 * uc) * B.TG + B.α * uc * B.Tc)) + B.Bσ ≤ B.Q := by
    have h := mul_le_mul_of_nonneg_left (add_le_add (add_le_add hBr hBG) hBc) hR.Lσ
    unfold Q
    linarith
  have hQ0 : 0 ≤ B.Q :=
    add_nonneg (mul_nonneg hR.Lσ (add_nonneg (add_nonneg hBr0 hBG0) hBc0)) hBσ0
  have hτ0 : 0 ≤ B.τ :=
    mul_nonneg (mul_nonneg hKs hR.Lσ)
      (add_nonneg (mul_nonneg hα (mul_nonneg hθG0 hHL))
        (mul_nonneg (mul_nonneg (mul_nonneg hα hψ) (by linarith)) hHL))
  have hKQ0 : 0 ≤ B.Ks * B.Q := mul_nonneg hKs hQ0
  have hε : B.Ks * B.Q ≤ B.epsBound := by
    unfold epsBound
    rw [le_div_iff₀ (by linarith)]
    linarith [mul_nonneg hKQ0 hτ0]
  -- `A_out` and `B_out` of Eq. (10).
  have hκg0 : 0 ≤ B.κg := mul_nonneg hθg0 hβY
  have hcx0 : 0 ≤ B.cx := mul_nonneg hux (by linarith)
  have hA : B.α * B.normY ≤ B.Aout := by
    have h1 : 0 ≤ B.α * B.κg := mul_nonneg hα hκg0
    have h2 : 0 ≤ B.κx := mul_nonneg (mul_nonneg hcx0 hα) (add_nonneg hY hκg0)
    unfold Aout
    linarith
  have hBx : B.ux * (B.normXs + B.α * B.normYtd) ≤ B.Bx := by
    unfold Bx
    linarith [mul_nonneg (mul_nonneg (mul_nonneg hux hux) hα) hYtd,
      mul_nonneg (mul_nonneg hcx0 hα) hBg0]
  have hBout : B.α * ((B.uA + φg1) * B.Tg) + B.ux * (B.normXs + B.α * B.normYtd) ≤ B.Bout := by
    have h := mul_le_mul_of_nonneg_left hBg hα
    unfold Bout
    linarith
  -- Assembly: `α ‖Y‖₂ K_s Q^{(1)} ≤ A_out K_s Q / (1 - τ)`.
  have hε1 := (mul_le_mul_of_nonneg_left hQ hKs).trans hε
  have hm1 := mul_le_mul_of_nonneg_left hε1 (mul_nonneg hα hY)
  have hm2 : B.α * B.normY * B.epsBound ≤ B.Aout * B.epsBound :=
    mul_le_mul_of_nonneg_right hA (hKQ0.trans hε)
  unfold Bσ at hm1
  unfold ρblock firstOrderSum E_uA E_ur E_uARr E_uG E_uARG E_uc E_uσ E_ug E_ux
  linarith

/-! ## Corollary 5.7: grouping at a common unit roundoff -/

/-- `E_r = α ‖Y‖₂ K_s L_σ (2u + γ_{n_loc}^{(u)} + C(P) u) T_r` (Eq. (14)). -/
noncomputable def E_r (u : ℝ) (nloc : ℕ) (CP : ℝ) : ℝ :=
  B.α * B.normY * B.Ks * B.Lσ * (2 * u + gammaQ nloc u + CP * u) * B.Tr

/-- `E_G = α² ‖Y‖₂ K_s L_σ (4u + γ_{n_loc}^{(u)} + C(P) u) T_G` (Eq. (14)). -/
noncomputable def E_G (u : ℝ) (nloc : ℕ) (CP : ℝ) : ℝ :=
  B.α ^ 2 * B.normY * B.Ks * B.Lσ * (4 * u + gammaQ nloc u + CP * u) * B.TG

/-- `E_inner = α² ‖Y‖₂ K_s L_σ u T_c` (Eq. (14)). -/
def E_inner (u : ℝ) : ℝ := B.α ^ 2 * B.normY * B.Ks * B.Lσ * u * B.Tc

/-- `E_σ = α ‖Y‖₂ K_s C_δ u D_δ √(sb)` (Eq. (14)). -/
noncomputable def E_σ (u : ℝ) : ℝ :=
  B.α * B.normY * B.Ks * B.Cδ * u * B.Dδ * Real.sqrt ((B.s * B.b : ℕ) : ℝ)

/-- `E_step = α (2u + γ_{sb}^{(u)}) T_g + u ‖x⁽ˢ⁾‖₂` (Eq. (14)). -/
noncomputable def E_step (u : ℝ) : ℝ :=
  B.α * (2 * u + gammaQ (B.s * B.b) u) * B.Tg + u * B.normXs

/-- **Grouping of Corollary 5.7** (Eq. (13), (14)): at a common unit roundoff `u`,

  `∑_* E_* ≤ E_step + E_r + E_G + E_inner + E_σ`.

Hypotheses: `u_A = u_σ = u_x = u`, the correction roundoff is `u`,
`κ_{AR,r} = κ_{AR,G} = C(P) u`; the first-order kernel factors satisfy
`φ_r^{(1)} ≤ γ_{n_loc}^{(u)}`, `φ_G^{(1)} ≤ γ_{n_loc}^{(u)}`,
`φ_g^{(1)} ≤ γ_{sb}^{(u)}` (by `le_gammaQ` this holds for `n_loc u`, `n_loc u`,
`s b u`); `‖Yᵀ d‖₂ ≤ T_g`; and `u`, `α`, `‖Y‖₂`, `K_s`, `L_σ`, `T_r`, `T_G`,
`T_g` are nonnegative. The inequality `‖Yᵀ d‖₂ ≤ T_g` is a hypothesis here.

The `T_r` summands carry `u`, `φ_r^{(1)}`, `C(P) u`, `u`; the `T_G` summands
carry `2u`, `φ_G^{(1)}`, `C(P) u`, `2u`; the `T_g` summands carry `u`,
`φ_g^{(1)}`, and `u` from `E_{u_x} ≤ u ‖x⁽ˢ⁾‖₂ + α u T_g`.

The grouped sum bounds only the first-order part `∑_* E_*` of `ρ_block`. It is
not a bound on `ρ_block` or on the error `‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂`, because `ρ_block`
also contains the remainder `R^{(2)}_mix ≥ 0` of
`ρblock_sub_firstOrderSum_nonneg`. -/
theorem firstOrderSum_le_grouped {u CP φr1 φG1 φg1 : ℝ} {nloc : ℕ}
    (huA : B.uA = u) (hκr : B.κr = CP * u) (hκG : B.κG = CP * u)
    (huσ : B.uσ = u) (hux : B.ux = u)
    (hφr : φr1 ≤ gammaQ nloc u) (hφG : φG1 ≤ gammaQ nloc u)
    (hφg : φg1 ≤ gammaQ (B.s * B.b) u) (hYtd : B.normYtd ≤ B.Tg)
    (hu : 0 ≤ u) (hα : 0 ≤ B.α) (hY : 0 ≤ B.normY) (hKs : 0 ≤ B.Ks)
    (hLσ : 0 ≤ B.Lσ) (hTr : 0 ≤ B.Tr) (hTG : 0 ≤ B.TG) (hTg : 0 ≤ B.Tg) :
    B.firstOrderSum u φr1 φG1 φg1 ≤
      B.E_step u + B.E_r u nloc CP + B.E_G u nloc CP + B.E_inner u + B.E_σ u := by
  have hc : 0 ≤ B.α * B.normY * B.Ks * B.Lσ :=
    mul_nonneg (mul_nonneg (mul_nonneg hα hY) hKs) hLσ
  have h1 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hφr hc) hTr
  have h2 := mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left hφG (mul_nonneg hα hc)) hTG
  have h3 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hφg hα) hTg
  have h4 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hYtd hα) hu
  unfold firstOrderSum E_uA E_ur E_uARr E_uG E_uARG E_uc E_uσ E_ug E_ux
    E_step E_r E_G E_inner E_σ
  rw [huA, hκr, hκG, huσ, hux]
  linarith

end LocalBudget

end SStep.CASGD
