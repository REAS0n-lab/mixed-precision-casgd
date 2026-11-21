-- SStep/CASGD/LocalModel.lean

import SStep.CASGD.Preliminaries

/-!
# Model of one outer iteration and the constants of Theorem 5.6

Definitions only. This module fixes the objects that the statement of
Theorem 5.6 refers to:

* `gammaQ`: the factor `γ_q^{(u)}` of Eq. (1).
* `opNorm2`, `rectOpNorm2`: the operator 2-norm as the least constant in
  `opNorm2Le`, `rectOpNorm2Le`.
* `CorrectionCoeffs`: the three coefficients of the correction error, with the
  values of Eq. (9) (`CorrectionCoeffs.paper`) and of Remark A.2
  (`CorrectionCoeffs.remark`).
* `KernelParams`: the symbolic coefficients of Theorem 5.6 (unit roundoffs,
  kernel factors, collective coefficients, `L_σ`, `C_δ`, `D_δ`) and the
  per-source factors of Eq. (8).
* `LocalBudget`: `KernelParams` together with the data-dependent scalars, and
  the budgets of Eq. (9), the coefficients of Eq. (10), and `ρ_block` of
  Eq. (11) as functions of them.
* `OuterIteration`: the exact and the computed quantities of one outer
  iteration of Algorithm 1, the source quantities of Eq. (7), and the two
  predicates `IsExact` (the exact inner loop of Appendix A.1) and `IsComputed`
  (the storage, kernel, collective, correction, residual, and update
  requirements under which Lemma A.1 is proved).

Vectors of residuals and margins are indexed by `Fin (s * b)`; row `i` belongs
to inner step `i / b`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-- The factor `γ_q^{(u)} = q u / (1 - q u)` of Eq. (1). -/
noncomputable def gammaQ (q : ℕ) (u : ℝ) : ℝ := ((q : ℝ) * u) / (1 - (q : ℝ) * u)

/-- Operator 2-norm of a square matrix: the infimum of the constants `c ≥ 0`
with `‖M x‖₂ ≤ c ‖x‖₂` for all `x`. -/
noncomputable def opNorm2 {n : ℕ} (M : Fin n → Fin n → ℝ) : ℝ :=
  sInf {c : ℝ | 0 ≤ c ∧ opNorm2Le M c}

/-- Operator 2-norm of a rectangular matrix: the infimum of the constants
`c ≥ 0` with `‖M x‖₂ ≤ c ‖x‖₂` for all `x`. -/
noncomputable def rectOpNorm2 {m n : ℕ} (M : Fin m → Fin n → ℝ) : ℝ :=
  sInf {c : ℝ | 0 ≤ c ∧ rectOpNorm2Le M c}

/-! ## Correction coefficients -/

/-- Coefficients of the correction error of line 11 of Algorithm 1. The
correction requirement `OuterIteration.IsComputed.correction` reads, for a row
`i` of inner step `j = i / b`,

  `|ẑ_i - r̂_i - α (Ĝ_L d̂)_i| ≤ ar |r̂_i| + α (aG + ac · j b) (|Ĝ_L| |d̂|)_i`.

`ar` multiplies the margin, `aG` is the part of the product-term factor that
does not grow with the reduction length, and `ac` is the part proportional to
the reduction length `j b`. -/
structure CorrectionCoeffs where
  /-- Coefficient of `|r̂|`. -/
  ar : ℝ
  /-- Length-independent coefficient of `|Ĝ_L| |d̂|`. -/
  aG : ℝ
  /-- Coefficient of `j b |Ĝ_L| |d̂|`. -/
  ac : ℝ

/-- Correction coefficients of Theorem 5.6: operands and output in the format
with unit roundoff `u_c`. With `γ_c = γ_{(s-1)b}^{(u_c)}`, the coefficients are
`u_c`, `2 u_c + u_c²`, and `u_c (1 + γ_c)(1 + u_c)²`; they are the coefficients
of `T_r`, `T_G`, and `T_c` in `B_c` of Eq. (9), up to the terms in `θ_r` and
`θ_G`. -/
noncomputable def CorrectionCoeffs.paper (s b : ℕ) (uc : ℝ) : CorrectionCoeffs where
  ar := uc
  aG := 2 * uc + uc ^ 2
  ac := uc * (1 + gammaQ ((s - 1) * b) uc) * (1 + uc) ^ 2

/-- Correction coefficients of Remark A.2: `cc` operands converted at unit
roundoff `u_{c,in}` and the output stored at unit roundoff `u_{c,out}`. With
`ν_in = (1 + u_{c,in})^{cc} - 1` and `ξ = (1 + u_c)²(1 + u_{c,out}) - 1`, the
coefficients are `(1 + u_c)(1 + u_{c,out}) - 1`, `(1 + ξ)(1 + ν_in) - 1`, and
`(1 + ξ)(1 + ν_in)(1 + γ_c) u_c`. -/
noncomputable def CorrectionCoeffs.remark (s b : ℕ) (uc ucin ucout : ℝ) (cc : ℕ) :
    CorrectionCoeffs where
  ar := (1 + uc) * (1 + ucout) - 1
  aG := ((1 + uc) ^ 2 * (1 + ucout)) * (1 + ucin) ^ cc - 1
  ac := ((1 + uc) ^ 2 * (1 + ucout)) * (1 + ucin) ^ cc
          * (1 + gammaQ ((s - 1) * b) uc) * uc

/-! ## Symbolic coefficients and the per-source factors of Eq. (8) -/

/-- The symbolic coefficients of Theorem 5.6. -/
structure KernelParams where
  /-- Lipschitz constant `L_σ` of the residual (Assumption 5.2). -/
  Lσ : ℝ
  /-- Unit roundoff `u_A` of the feature storage. -/
  uA : ℝ
  /-- Kernel factor `φ_r` of the margin GEMV (Eq. (2)). -/
  φr : ℝ
  /-- Collective coefficient `κ_{AR,r}` of the margin AllReduce (Eq. (5)). -/
  κr : ℝ
  /-- Kernel factor `φ_G` of the Gram matrix GEMM (Eq. (2)). -/
  φG : ℝ
  /-- Collective coefficient `κ_{AR,G}` of the Gram matrix AllReduce (Eq. (5)). -/
  κG : ℝ
  /-- Coefficients of the correction error. -/
  corr : CorrectionCoeffs
  /-- Residual-kernel rounding coefficient `C_δ` (Assumption 5.2). -/
  Cδ : ℝ
  /-- Unit roundoff `u_σ` of the residual kernel. -/
  uσ : ℝ
  /-- Residual bound `D_δ` (Assumption 5.2). -/
  Dδ : ℝ
  /-- Kernel factor `φ_g` of the descent-direction GEMV (Eq. (2)). -/
  φg : ℝ
  /-- Unit roundoff `u_x` of the weight update. -/
  ux : ℝ

namespace KernelParams

variable (R : KernelParams)

/-- All coefficients are nonnegative. -/
structure Nonneg : Prop where
  Lσ : 0 ≤ R.Lσ
  uA : 0 ≤ R.uA
  φr : 0 ≤ R.φr
  κr : 0 ≤ R.κr
  φG : 0 ≤ R.φG
  κG : 0 ≤ R.κG
  ar : 0 ≤ R.corr.ar
  aG : 0 ≤ R.corr.aG
  ac : 0 ≤ R.corr.ac
  Cδ : 0 ≤ R.Cδ
  uσ : 0 ≤ R.uσ
  Dδ : 0 ≤ R.Dδ
  φg : 0 ≤ R.φg
  ux : 0 ≤ R.ux

/-- `θ_r = (1 + u_A)(1 + φ_r)(1 + κ_{AR,r}) - 1` (Eq. (8)). -/
def θr : ℝ := (1 + R.uA) * (1 + R.φr) * (1 + R.κr) - 1

/-- `θ_G = (1 + u_A)²(1 + φ_G)(1 + κ_{AR,G}) - 1` (Eq. (8)). -/
def θG : ℝ := (1 + R.uA) ^ 2 * (1 + R.φG) * (1 + R.κG) - 1

/-- `θ_g = (1 + u_A)(1 + φ_g) - 1` (Eq. (8)). -/
def θg : ℝ := (1 + R.uA) * (1 + R.φg) - 1

/-- `ψ_c` (Eq. (8)) as `aG + ac · (s - 1) b`. For `CorrectionCoeffs.paper` this
equals `(1 + u_c)²(1 + γ_c) - 1`, and for `CorrectionCoeffs.remark` it equals
`(1 + ξ)(1 + ν_in)(1 + γ_c) - 1`. -/
def ψc (s b : ℕ) : ℝ := R.corr.aG + R.corr.ac * (((s - 1) * b : ℕ) : ℝ)

end KernelParams

namespace KernelParams.Nonneg

variable {R : KernelParams} (hR : R.Nonneg)
include hR

/-- `θ_r ≥ 0` (Eq. (8)) for nonnegative coefficients. -/
theorem θr_nonneg : 0 ≤ R.θr := by
  have h : 1 ≤ (1 + R.uA) * (1 + R.φr) * (1 + R.κr) :=
    one_le_mul_of_one_le_of_one_le
      (one_le_mul_of_one_le_of_one_le (by linarith [hR.uA]) (by linarith [hR.φr]))
      (by linarith [hR.κr])
  unfold KernelParams.θr
  linarith

/-- `θ_G ≥ 0` (Eq. (8)) for nonnegative coefficients. -/
theorem θG_nonneg : 0 ≤ R.θG := by
  have h : 1 ≤ (1 + R.uA) ^ 2 * (1 + R.φG) * (1 + R.κG) :=
    one_le_mul_of_one_le_of_one_le
      (one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith [hR.uA]))
        (by linarith [hR.φG]))
      (by linarith [hR.κG])
  unfold KernelParams.θG
  linarith

/-- `θ_g ≥ 0` (Eq. (8)) for nonnegative coefficients. -/
theorem θg_nonneg : 0 ≤ R.θg := by
  have h : 1 ≤ (1 + R.uA) * (1 + R.φg) :=
    one_le_mul_of_one_le_of_one_le (by linarith [hR.uA]) (by linarith [hR.φg])
  unfold KernelParams.θg
  linarith

/-- `ψ_c ≥ 0` (Eq. (8)) for nonnegative coefficients. -/
theorem ψc_nonneg (s b : ℕ) : 0 ≤ R.ψc s b :=
  add_nonneg hR.aG (mul_nonneg hR.ac (Nat.cast_nonneg _))

end KernelParams.Nonneg

/-! ## Budgets of Eq. (9), coefficients of Eq. (10), and `ρ_block` of Eq. (11) -/

/-- The scalars that determine the bound of Theorem 5.6: the symbolic
coefficients, `s`, `b`, `α`, and the data-dependent quantities named in the
last sentence of the theorem. -/
structure LocalBudget extends KernelParams where
  /-- Inner steps per outer iteration. -/
  s : ℕ
  /-- Mini-batch size. -/
  b : ℕ
  /-- Step size `α = η / b`. -/
  α : ℝ
  /-- Amplification factor `K_s` (Eq. (6)). -/
  Ks : ℝ
  /-- `‖H_L‖₂`. -/
  normHL : ℝ
  /-- `‖Y‖₂`. -/
  normY : ℝ
  /-- `β_Y = ‖|Y|‖₂`. -/
  βY : ℝ
  /-- `T_r = ‖|Y| |x|‖₂` (Eq. (7)). -/
  Tr : ℝ
  /-- `T_G = ‖H_L |d|‖₂` (Eq. (7)). -/
  TG : ℝ
  /-- `T_c` (Eq. (7)). -/
  Tc : ℝ
  /-- `T_g = ‖|Y|ᵀ |d|‖₂` (Eq. (7)). -/
  Tg : ℝ
  /-- `‖x⁽ˢ⁾‖₂`. -/
  normXs : ℝ
  /-- `‖Yᵀ d‖₂`. -/
  normYtd : ℝ

namespace LocalBudget

variable (B : LocalBudget)

/-- `ψ_c` (Eq. (8)). -/
def ψc : ℝ := B.toKernelParams.ψc B.s B.b

/-- `B_r = θ_r T_r` (Eq. (9)). -/
def Br : ℝ := B.θr * B.Tr

/-- `B_G = α θ_G T_G` (Eq. (9)). -/
def BG : ℝ := B.α * B.θG * B.TG

/-- `D_G = θ_G ‖H_L‖₂` (Eq. (9)). -/
def DG : ℝ := B.θG * B.normHL

/-- `B_c` (Eq. (9)), in the coefficients of `CorrectionCoeffs`:
`ar (1 + θ_r) T_r + α (aG + ψ_c θ_G) T_G + α ac T_c`. -/
def Bc : ℝ :=
  B.corr.ar * (1 + B.θr) * B.Tr + B.α * (B.corr.aG + B.ψc * B.θG) * B.TG
    + B.α * B.corr.ac * B.Tc

/-- `κ_c = α ψ_c (1 + θ_G) ‖H_L‖₂` (Eq. (9)). -/
def κc : ℝ := B.α * B.ψc * (1 + B.θG) * B.normHL

/-- `B_σ = C_δ u_σ D_δ √(sb)` (Eq. (9)). -/
noncomputable def Bσ : ℝ := B.Cδ * B.uσ * B.Dδ * Real.sqrt ((B.s * B.b : ℕ) : ℝ)

/-- `B_g = θ_g T_g` (Eq. (9)). -/
def Bg : ℝ := B.θg * B.Tg

/-- `κ_g = θ_g β_Y` (Eq. (9)). -/
def κg : ℝ := B.θg * B.βY

/-- `c_x = u_x (2 + u_x)` (Eq. (9)). -/
def cx : ℝ := B.ux * (2 + B.ux)

/-- `B_x = u_x ‖x⁽ˢ⁾‖₂ + u_x (1 + u_x) α ‖Yᵀ d‖₂ + c_x α B_g` (Eq. (9)). -/
def Bx : ℝ :=
  B.ux * B.normXs + B.ux * (1 + B.ux) * B.α * B.normYtd + B.cx * B.α * B.Bg

/-- `κ_x = c_x α (‖Y‖₂ + κ_g)` (Eq. (9)). -/
def κx : ℝ := B.cx * B.α * (B.normY + B.κg)

/-- `Q = L_σ (B_r + B_G + B_c) + B_σ` (Eq. (10)). -/
noncomputable def Q : ℝ := B.Lσ * (B.Br + B.BG + B.Bc) + B.Bσ

/-- `τ = K_s L_σ (α D_G + κ_c)` (Eq. (10)). -/
def τ : ℝ := B.Ks * B.Lσ * (B.α * B.DG + B.κc)

/-- `A_out = α ‖Y‖₂ + α κ_g + κ_x` (Eq. (10)). -/
def Aout : ℝ := B.α * B.normY + B.α * B.κg + B.κx

/-- `B_out = α B_g + B_x` (Eq. (10)). -/
def Bout : ℝ := B.α * B.Bg + B.Bx

/-- The bound `K_s Q / (1 - τ)` on the residual-history error `‖d̂ - d‖₂`
(Theorem 5.6). -/
noncomputable def epsBound : ℝ := B.Ks * B.Q / (1 - B.τ)

/-- `ρ_block = A_out K_s Q / (1 - τ) + B_out` (Eq. (11)). -/
noncomputable def ρblock : ℝ := B.Aout * B.epsBound + B.Bout

end LocalBudget

/-! ## One outer iteration -/

/-- The quantities of one outer iteration of Algorithm 1 with `s` inner steps,
mini-batch size `b`, `n` features, and `P` ranks: the sampled block, the
starting iterate, the exact inner loop and iterate, and the computed
quantities. The relations among them are the predicates `IsExact` and
`IsComputed`. -/
structure OuterIteration (s b n P : ℕ) where
  /-- Step size `α = η / b`. -/
  α : ℝ
  /-- Residual `δ(r, y)`: first argument the margin, second the label. -/
  δ : ℝ → ℝ → ℝ
  /-- Sampled block `Y`, one row per sampled row of `A`. -/
  Y : Fin (s * b) → Fin n → ℝ
  /-- Labels `y_I` of the sampled rows. -/
  y : Fin (s * b) → ℝ
  /-- Starting iterate `x`, common to the exact and the computed iteration. -/
  x : Fin n → ℝ
  /-- Rank that owns feature `k` (the block-column partition). -/
  rk : Fin n → Fin P
  /-- Exact residual history `d`. -/
  d : Fin (s * b) → ℝ
  /-- Exact corrected margins `z`. -/
  z : Fin (s * b) → ℝ
  /-- Exact iterate `x⁽ˢ⁾`. -/
  xs : Fin n → ℝ
  /-- Stored block `Ỹ`. -/
  Yt : Fin (s * b) → Fin n → ℝ
  /-- Rank-local margins `v_p`, the inputs of the margin AllReduce. -/
  v : Fin P → Fin (s * b) → ℝ
  /-- AllReduced margin `r̂`. -/
  rhat : Fin (s * b) → ℝ
  /-- Rank-local Gram matrices `W_p`, the inputs of the Gram matrix AllReduce. -/
  W : Fin P → Fin (s * b) → Fin (s * b) → ℝ
  /-- AllReduced Gram matrix `Ĝ`. -/
  Ghat : Fin (s * b) → Fin (s * b) → ℝ
  /-- Computed corrected margins `ẑ`. -/
  zhat : Fin (s * b) → ℝ
  /-- Computed residual history `d̂`. -/
  dhat : Fin (s * b) → ℝ
  /-- Computed descent direction `ĝ`. -/
  ghat : Fin n → ℝ
  /-- Computed iterate `x̂⁽ˢ⁾`. -/
  xhat : Fin n → ℝ

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

/-- Exact margin `r = Y x`. -/
def r : Fin (s * b) → ℝ := fun i => ∑ k : Fin n, D.Y i k * D.x k

/-- Gram matrix `G = Y Yᵀ`. -/
def G : Fin (s * b) → Fin (s * b) → ℝ := fun i j => ∑ k : Fin n, D.Y i k * D.Y j k

/-- `G_L`, the strict block lower triangular part of `G`. -/
def G_L : Fin (s * b) → Fin (s * b) → ℝ := strictBlockLower b D.G

/-- `H = |Y| |Y|ᵀ`. -/
def H : Fin (s * b) → Fin (s * b) → ℝ := fun i j => ∑ k : Fin n, |D.Y i k| * |D.Y j k|

/-- `H_L`, the strict block lower triangular part of `|Y| |Y|ᵀ` (Section 5.3). -/
def H_L : Fin (s * b) → Fin (s * b) → ℝ := strictBlockLower b D.H

/-- `Yᵀ d`. -/
def Ytd : Fin n → ℝ := fun k => ∑ i : Fin (s * b), D.Y i k * D.d i

/-- `Ĝ_L`, the strict block lower triangular part of the AllReduced Gram
matrix. -/
def Ghat_L : Fin (s * b) → Fin (s * b) → ℝ := strictBlockLower b D.Ghat

/-- `|G_L| ≤ H_L` entrywise. -/
theorem abs_G_L_le (i j : Fin (s * b)) : |D.G_L i j| ≤ D.H_L i j :=
  strictBlockLower_abs_le_mask b D.G D.H i j
    ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun _ _ => (abs_mul _ _).le))

/-- Residual-history error `ε = d̂ - d`. -/
def ε : Fin (s * b) → ℝ := fun i => D.dhat i - D.d i

/-- `N = L_σ α |G_L|`, the matrix of Eq. (6) and Eq. (20). -/
def Nmat (Lσ : ℝ) : Fin (s * b) → Fin (s * b) → ℝ :=
  strictBlockLower b (fun i j => Lσ * D.α * |D.G i j|)

/-- `T_r = ‖|Y| |x|‖₂` (Eq. (7)). -/
noncomputable def Tr : ℝ := vecNorm2 (fun i : Fin (s * b) => ∑ k : Fin n, |D.Y i k| * |D.x k|)

/-- `T_G = ‖H_L |d|‖₂` (Eq. (7)). -/
noncomputable def TG : ℝ :=
  vecNorm2 (fun i : Fin (s * b) => ∑ j : Fin (s * b), D.H_L i j * |D.d j|)

/-- `T_g = ‖|Y|ᵀ |d|‖₂` (Eq. (7)). -/
noncomputable def Tg : ℝ := vecNorm2 (fun k : Fin n => ∑ i : Fin (s * b), |D.Y i k| * |D.d i|)

/-- `T_c² = ∑_{j<s} (j b ‖G_{j,<j}‖_F ‖d_{<j}‖₂)²` (Eq. (7)). The Frobenius
norm of block row `j` of `G_L` is taken over the rows `i` with `i / b = j`, and
`d_{<j}` collects the entries `c` with `c / b < j`. The term `j = 0` is zero. -/
noncomputable def TcSq : ℝ :=
  ∑ j ∈ Finset.range s,
    (((j * b : ℕ) : ℝ)) ^ 2
      * (∑ i : Fin (s * b), if (i : ℕ) / b = j then ∑ c : Fin (s * b), D.G_L i c ^ 2 else 0)
      * (∑ c : Fin (s * b), if (c : ℕ) / b < j then D.d c ^ 2 else 0)

/-- `T_c` (Eq. (7)). -/
noncomputable def Tc : ℝ := Real.sqrt D.TcSq

/-- The exact inner loop and iterate of Appendix A.1: `z = r + α G_L d`,
`d = δ(z, y_I)`, and `x⁽ˢ⁾ = x + α Yᵀ d`. -/
structure IsExact : Prop where
  margin : ∀ i, D.z i = D.r i + D.α * ∑ j : Fin (s * b), D.G_L i j * D.d j
  residual : ∀ i, D.d i = D.δ (D.z i) (D.y i)
  update : ∀ k, D.xs k = D.x k + D.α * D.Ytd k

/-- Requirements on the computed quantities, in the order of Algorithm 1 and
of the proof of Lemma A.1.

* `storage`: `|Ỹ - Y| ≤ u_A |Y|` (Section 3.2).
* `marginKernel`, `gramKernel`, `descentKernel`: the kernel-factor requirement
  Eq. (2) for the rank-local margin GEMV, the rank-local Gram matrix GEMM, and
  the descent-direction GEMV, each applied to the stored block.
* `marginAllReduce`, `gramAllReduce`: the AllReduce requirement Eq. (5).
* `correction`: the correction error in the coefficients of
  `CorrectionCoeffs`; see `CorrectionCoeffs`.
* `residualKernel`: Assumption 5.2 for the residual kernel at computed margins
  with `|ẑ| ≤ z_max`.
* `update`: the weight update with two roundings,
  `x̂⁽ˢ⁾ = (x + α ĝ (1 + ϑ₃))(1 + ϑ₄)`, `|ϑ₃|, |ϑ₄| ≤ u_x`. -/
structure IsComputed (R : KernelParams) (zmax : ℝ) : Prop where
  storage : ∀ i k, |D.Yt i k - D.Y i k| ≤ R.uA * |D.Y i k|
  marginKernel : ∀ p i,
    |D.v p i - ∑ k : Fin n, (if D.rk k = p then D.Yt i k * D.x k else 0)| ≤
      R.φr * ∑ k : Fin n, (if D.rk k = p then |D.Yt i k| * |D.x k| else 0)
  marginAllReduce : ∀ i,
    |D.rhat i - ∑ p : Fin P, D.v p i| ≤ R.κr * ∑ p : Fin P, |D.v p i|
  gramKernel : ∀ p i j,
    |D.W p i j - ∑ k : Fin n, (if D.rk k = p then D.Yt i k * D.Yt j k else 0)| ≤
      R.φG * ∑ k : Fin n, (if D.rk k = p then |D.Yt i k| * |D.Yt j k| else 0)
  gramAllReduce : ∀ i j,
    |D.Ghat i j - ∑ p : Fin P, D.W p i j| ≤ R.κG * ∑ p : Fin P, |D.W p i j|
  correction : ∀ i,
    |D.zhat i - D.rhat i - D.α * ∑ j : Fin (s * b), D.Ghat_L i j * D.dhat j| ≤
      R.corr.ar * |D.rhat i|
        + D.α * (R.corr.aG + R.corr.ac * ((((i : ℕ) / b * b : ℕ)) : ℝ))
            * ∑ j : Fin (s * b), |D.Ghat_L i j| * |D.dhat j|
  residualKernel : ∀ i, |D.zhat i| ≤ zmax →
    |D.dhat i - D.δ (D.zhat i) (D.y i)| ≤ R.Cδ * R.uσ * R.Dδ
  descentKernel : ∀ k,
    |D.ghat k - ∑ i : Fin (s * b), D.Yt i k * D.dhat i| ≤
      R.φg * ∑ i : Fin (s * b), |D.Yt i k| * |D.dhat i|
  update : ∀ k, ∃ ϑ₃ ϑ₄ : ℝ, |ϑ₃| ≤ R.ux ∧ |ϑ₄| ≤ R.ux ∧
    D.xhat k = (D.x k + D.α * D.ghat k * (1 + ϑ₃)) * (1 + ϑ₄)

/-- The `ε`-free part `q_c^ex` of the correction error in Lemma A.1(iii):

  `ar (1 + θ_r) |Y| |x| + α (aG + ac · j b) |G_L| |d| + α ψ_c θ_G H_L |d|`,

with `j = i / b` in row `i`. -/
def qcEx (R : KernelParams) : Fin (s * b) → ℝ := fun i =>
  R.corr.ar * (1 + R.θr) * (∑ k : Fin n, |D.Y i k| * |D.x k|)
    + D.α * (R.corr.aG + R.corr.ac * ((((i : ℕ) / b * b : ℕ)) : ℝ))
        * (∑ j : Fin (s * b), |D.G_L i j| * |D.d j|)
    + D.α * R.ψc s b * R.θG * (∑ j : Fin (s * b), D.H_L i j * |D.d j|)

/-- The budget of Theorem 5.6 for this outer iteration: the source quantities
of Eq. (7), `‖x⁽ˢ⁾‖₂`, and `‖Yᵀ d‖₂` are those of `D`; `Ks`, `nH`, `nY`, and
`βY` stand for `K_s`, `‖H_L‖₂`, `‖Y‖₂`, and `β_Y`. -/
noncomputable def budget (R : KernelParams) (Ks nH nY βY : ℝ) : LocalBudget where
  toKernelParams := R
  s := s
  b := b
  α := D.α
  Ks := Ks
  normHL := nH
  normY := nY
  βY := βY
  Tr := D.Tr
  TG := D.TG
  Tc := D.Tc
  Tg := D.Tg
  normXs := vecNorm2 D.xs
  normYtd := vecNorm2 D.Ytd

end OuterIteration

/-! ## The GLM objective and its mini-batch gradient -/

/-- `F(x) = m⁻¹ ∑_i ℓ(a_i x, y_i)` (Assumption 5.5), for a per-sample loss
`ℓ(r, y)` of the margin `r` and the label `y`. -/
noncomputable def glmObjective {m n : ℕ} (ℓ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ)
    (yv : Fin m → ℝ) (x : Fin n → ℝ) : ℝ :=
  (m : ℝ)⁻¹ * ∑ i : Fin m, ℓ (∑ k : Fin n, A i k * x k) (yv i)

/-- Gradient of the loss of sample `i`: `-δ(a_i x, y_i) a_i`, where
`δ = -∂ℓ/∂r` is the residual (Assumption 5.2). -/
def glmSampleGradient {m n : ℕ} (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ)
    (yv : Fin m → ℝ) (i : Fin m) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun k => -(δ (∑ k' : Fin n, A i k' * x k') (yv i)) * A i k

/-- `∇F(x) = -m⁻¹ Aᵀ δ(A x, y)` (Appendix A.4). -/
noncomputable def glmGradient {m n : ℕ} (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ)
    (yv : Fin m → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun k => (m : ℝ)⁻¹ * ∑ i : Fin m, glmSampleGradient δ A yv i x k

/-- Mini-batch gradient `∇F_I(x) = b⁻¹ ∑_{t<b} ∇ℓ_{I(t)}(x)` for a mini-batch
`I` of `b` row indices. -/
noncomputable def glmBatchGradient {m n : ℕ} (δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ)
    (yv : Fin m → ℝ) (b : ℕ) (x : Fin n → ℝ) (I : Fin b → Fin m) : Fin n → ℝ :=
  fun k => (b : ℝ)⁻¹ * ∑ t : Fin b, glmSampleGradient δ A yv (I t) x k

end SStep.CASGD
