import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Positivity
import Mathlib.Topology.MetricSpace.Pseudo.Defs
import SStep.CASGD.FirstOrder

/-!
# Quadratic remainder in Eq. (12)

Scale the roundoffs along a fixed direction and hold the block data and
symbolic coefficients fixed. The factors of Section 3.2 and the main
correction model of Theorem 5.6 give a continuous quadratic remainder
near zero. The sign is covered by
`LocalBudget.ρblock_sub_firstOrderSum_nonneg` under its hypotheses.
-/

open Filter Topology

namespace SStep.CASGD.RmixSecondOrder

/-- A constant and linear term, followed by t² times a function continuous at zero. -/
def Expands (f : ℝ → ℝ) (value slope : ℝ) : Prop :=
  ∃ r : ℝ → ℝ, ContinuousAt r 0 ∧
    ∀ᶠ t in 𝓝 (0 : ℝ), f t = value + t * slope + t ^ 2 * r t

namespace Expands

theorem constant (a : ℝ) : Expands (fun _ => a) a 0 := by
  refine ⟨fun _ => 0, continuousAt_const, Eventually.of_forall ?_⟩
  intro t
  simp

theorem linear (b : ℝ) : Expands (fun t => t * b) 0 b := by
  refine ⟨fun _ => 0, continuousAt_const, Eventually.of_forall ?_⟩
  intro t
  simp

theorem add {f g : ℝ → ℝ} {a b c d : ℝ}
    (hf : Expands f a b) (hg : Expands g c d) :
    Expands (fun t => f t + g t) (a + c) (b + d) := by
  obtain ⟨r, hr, hfr⟩ := hf
  obtain ⟨s, hs, hgs⟩ := hg
  refine ⟨fun t => r t + s t, hr.add hs, ?_⟩
  filter_upwards [hfr, hgs] with t ht hu
  rw [ht, hu]
  ring

theorem addOne {f : ℝ → ℝ} {d : ℝ} (hf : Expands f 0 d) :
    Expands (fun t => 1 + f t) 1 d := by
  simpa using (constant 1).add hf

theorem subOne {f : ℝ → ℝ} {d : ℝ} (hf : Expands f 1 d) :
    Expands (fun t => f t - 1) 0 d := by
  obtain ⟨r, hr, hfr⟩ := hf
  refine ⟨r, hr, ?_⟩
  filter_upwards [hfr] with t ht
  rw [ht]
  ring

theorem mul {f g : ℝ → ℝ} {a b c d : ℝ}
    (hf : Expands f a b) (hg : Expands g c d) :
    Expands (fun t => f t * g t) (a * c) (a * d + b * c) := by
  obtain ⟨r, hr, hfr⟩ := hf
  obtain ⟨s, hs, hgs⟩ := hg
  refine ⟨fun t => b * d + a * s t + r t * (c + t * d + t ^ 2 * s t)
      + t * b * s t, by fun_prop, ?_⟩
  filter_upwards [hfr, hgs] with t ht hu
  rw [ht, hu]
  ring

theorem mulOne {f g : ℝ → ℝ} {b d : ℝ}
    (hf : Expands f 1 b) (hg : Expands g 1 d) :
    Expands (fun t => f t * g t) 1 (b + d) := by
  simpa [add_comm] using hf.mul hg

theorem constMul {f : ℝ → ℝ} {a b : ℝ} (hf : Expands f a b) (k : ℝ) :
    Expands (fun t => k * f t) (k * a) (k * b) := by
  simpa using (constant k).mul hf

theorem mulConst {f : ℝ → ℝ} {a b : ℝ} (hf : Expands f a b) (k : ℝ) :
    Expands (fun t => f t * k) (a * k) (b * k) := by
  simpa using hf.mul (constant k)

theorem invOneSub {f : ℝ → ℝ} {b : ℝ} (hf : Expands f 0 b) :
    Expands (fun t => 1 / (1 - f t)) 1 b := by
  obtain ⟨r, hr, heq⟩ := hf
  let denom : ℝ → ℝ := fun t => 1 - (0 + t * b + t ^ 2 * r t)
  have hd : ContinuousAt denom 0 := by
    dsimp [denom]
    fun_prop
  have hd0 : denom 0 ≠ 0 := by simp [denom]
  have hdn : ∀ᶠ t in 𝓝 (0 : ℝ), denom t ≠ 0 := hd.eventually_ne hd0
  refine ⟨fun t => (r t + b * (b + t * r t)) / denom t, ?_, ?_⟩
  · exact (show ContinuousAt (fun t => r t + b * (b + t * r t)) 0 by fun_prop).div hd hd0
  · filter_upwards [heq, hdn] with t ht hn
    rw [ht]
    change 1 / denom t = 1 + t * b + t ^ 2 * ((r t + b * (b + t * r t)) / denom t)
    field_simp [hn]
    dsimp [denom]
    ring

theorem powOneAdd (u : ℝ) (c : ℕ) :
    Expands (fun t => (1 + t * u) ^ c) 1 ((c : ℝ) * u) := by
  induction c with
  | zero => simpa using constant 1
  | succ c ih =>
    simpa only [pow_succ, Nat.cast_succ, add_mul, one_mul] using ih.mulOne (linear u).addOne

theorem quadraticBound {f : ℝ → ℝ} {d : ℝ} (hf : Expands f 0 d) :
    ∃ C ε : ℝ, 0 ≤ C ∧ 0 < ε ∧
      ∀ t : ℝ, |t| < ε → |f t - t * d| ≤ C * t ^ 2 := by
  obtain ⟨r, hr, heq⟩ := hf
  obtain ⟨ε₁, hε₁, hsub⟩ := Metric.eventually_nhds_iff.mp heq
  obtain ⟨ε₂, hε₂, hclose⟩ := Metric.continuousAt_iff.mp hr 1 zero_lt_one
  refine ⟨|r 0| + 1, min ε₁ ε₂, by positivity, lt_min hε₁ hε₂, ?_⟩
  intro t ht
  have hd₁ : dist t 0 < ε₁ := by
    simpa [Real.dist_eq] using lt_of_lt_of_le ht (min_le_left ε₁ ε₂)
  have hd₂ : dist t 0 < ε₂ := by
    simpa [Real.dist_eq] using lt_of_lt_of_le ht (min_le_right ε₁ ε₂)
  have htEq := hsub hd₁
  change f t = 0 + t * d + t ^ 2 * r t at htEq
  have hrclose : |r t - r 0| < 1 := by
    simpa [Real.dist_eq] using hclose hd₂
  have hrBound : |r t| ≤ |r 0| + 1 := by
    have h := abs_sub_abs_le_abs_sub (r t) (r 0)
    linarith
  rw [htEq, show 0 + t * d + t ^ 2 * r t - t * d = t ^ 2 * r t by ring,
    abs_mul, abs_of_nonneg (sq_nonneg t), mul_comm (t ^ 2) (|r t|)]
  exact mul_le_mul_of_nonneg_right hrBound (sq_nonneg t)

end Expands

theorem gammaQ_expands (q : ℕ) (u : ℝ) :
    Expands (fun t => gammaQ q (t * u)) 0 ((q : ℝ) * u) := by
  let a : ℝ := (q : ℝ) * u
  have h := (Expands.linear a).mul (Expands.linear a).invOneSub
  simpa [gammaQ, a, div_eq_mul_inv, mul_assoc, mul_left_comm, mul_comm] using h

/-- The output-store factor is one when its rounding is charged to the collective. -/
noncomputable def kernelFactor (q c : ℕ) (uin uacc uout t : ℝ) : ℝ :=
  (1 + t * uin) ^ c * (1 + gammaQ q (t * uacc)) * (1 + t * uout) - 1

theorem kernelFactor_expands (q c : ℕ) (uin uacc uout : ℝ) :
    Expands (kernelFactor q c uin uacc uout) 0
      ((c : ℝ) * uin + (q : ℝ) * uacc + uout) := by
  have h := ((Expands.powOneAdd uin c).mulOne (gammaQ_expands q uacc).addOne).mulOne
    (Expands.linear uout).addOne
  simpa only [kernelFactor] using! h.subOne

/-- Hold the data and the symbolic coefficients fixed as the roundoffs scale. -/
noncomputable def scaledBudget (B : LocalBudget) (uc : ℝ)
    (φr φG φg : ℝ → ℝ) (t : ℝ) : LocalBudget :=
  { B with
    toKernelParams :=
      { B.toKernelParams with
        uA := t * B.uA, φr := φr t, φG := φG t, φg := φg t
        κr := t * B.κr, κG := t * B.κG
        corr := CorrectionCoeffs.paper B.s B.b (t * uc)
        uσ := t * B.uσ, ux := t * B.ux } }

/-- Relate the slope in the quadratic bound to the first-order sum at the scaled budget. -/
theorem firstOrderSum_scaled (B : LocalBudget) (uc : ℝ) (φr φG φg : ℝ → ℝ)
    (r1 G1 g1 t : ℝ) :
    (scaledBudget B uc φr φG φg t).firstOrderSum (t * uc) (t * r1) (t * G1) (t * g1) =
      t * B.firstOrderSum uc r1 G1 g1 := by
  simp only [LocalBudget.firstOrderSum, LocalBudget.E_uA, LocalBudget.E_ur,
    LocalBudget.E_uARr, LocalBudget.E_uG, LocalBudget.E_uARG, LocalBudget.E_uc,
    LocalBudget.E_uσ, LocalBudget.E_ug, LocalBudget.E_ux, scaledBudget]
  ring

/-- The slope of the block budget is exactly the sum of the nine rows of Eq. (12).
Symbolic kernel factors may be used when they admit the indicated expansions. -/
theorem rho_expands (B : LocalBudget) (uc : ℝ) {φr φG φg : ℝ → ℝ}
    {r1 G1 g1 : ℝ} (hr : Expands φr 0 r1) (hG : Expands φG 0 G1)
    (hg : Expands φg 0 g1) :
    Expands (fun t => (scaledBudget B uc φr φG φg t).ρblock) 0
      (B.firstOrderSum uc r1 G1 g1) := by
  let S := scaledBudget B uc φr φG φg
  let tr := B.uA + r1 + B.κr
  let tG := (B.uA + B.uA) + G1 + B.κG
  let tg := B.uA + g1
  let jc : ℝ := (((B.s - 1) * B.b : ℕ) : ℝ)
  let ψ := 2 * uc + uc * jc
  let A0 := B.α * B.normY
  let q1 := B.Lσ * (tr * B.Tr + (B.α * tG) * B.TG +
    (uc * B.Tr + (B.α * (2 * uc)) * B.TG + (B.α * uc) * B.Tc)) +
    ((B.Cδ * B.uσ) * B.Dδ) * Real.sqrt ((B.s * B.b : ℕ) : ℝ)
  let o1 := B.α * (tg * B.Tg) + (B.ux * B.normXs + (B.ux * B.α) * B.normYtd)
  have hA := (Expands.linear B.uA).addOne
  have hθr : Expands (fun t => (S t).θr) 0 tr := by
    have h := (hA.mulOne hr.addOne).mulOne (Expands.linear B.κr).addOne
    simpa [S, scaledBudget, KernelParams.θr, tr] using h.subOne
  have hθG : Expands (fun t => (S t).θG) 0 tG := by
    have h := ((hA.mulOne hA).mulOne hG.addOne).mulOne (Expands.linear B.κG).addOne
    simpa [S, scaledBudget, KernelParams.θG, pow_two, tG] using h.subOne
  have hθg : Expands (fun t => (S t).θg) 0 tg := by
    have h := hA.mulOne hg.addOne
    simpa [S, scaledBudget, KernelParams.θg, tg] using h.subOne
  have hu := Expands.linear uc
  have har : Expands (fun t => (S t).corr.ar) 0 uc := by
    simpa [S, scaledBudget, CorrectionCoeffs.paper] using hu
  have haG : Expands (fun t => (S t).corr.aG) 0 (2 * uc) := by
    simpa [S, scaledBudget, CorrectionCoeffs.paper, pow_two] using
      (hu.constMul 2).add (hu.mul hu)
  have hac : Expands (fun t => (S t).corr.ac) 0 uc := by
    simpa [S, scaledBudget, CorrectionCoeffs.paper, pow_two] using
      (hu.mul (gammaQ_expands ((B.s - 1) * B.b) uc).addOne).mul (hu.addOne.mul hu.addOne)
  have hψ : Expands (fun t => (S t).ψc) 0 ψ := by
    simpa [S, scaledBudget, LocalBudget.ψc, KernelParams.ψc, ψ, jc] using haG.add (hac.mulConst jc)
  have hBr : Expands (fun t => (S t).Br) 0 (tr * B.Tr) := by
    simpa [S, scaledBudget, LocalBudget.Br] using hθr.mulConst B.Tr
  have hBG : Expands (fun t => (S t).BG) 0 ((B.α * tG) * B.TG) := by
    simpa [S, scaledBudget, LocalBudget.BG] using (hθG.constMul B.α).mulConst B.TG
  have hBc : Expands (fun t => (S t).Bc) 0
      (uc * B.Tr + (B.α * (2 * uc)) * B.TG + (B.α * uc) * B.Tc) := by
    simpa [S, scaledBudget, LocalBudget.Bc] using
      (((har.mul hθr.addOne).mulConst B.Tr).add
        (((haG.add (hψ.mul hθG)).constMul B.α).mulConst B.TG)).add
        ((hac.constMul B.α).mulConst B.Tc)
  have hBσ : Expands (fun t => (S t).Bσ) 0
      (((B.Cδ * B.uσ) * B.Dδ) * Real.sqrt ((B.s * B.b : ℕ) : ℝ)) := by
    simpa [S, scaledBudget, LocalBudget.Bσ] using
      (((Expands.linear B.uσ).constMul B.Cδ).mulConst B.Dδ).mulConst
        (Real.sqrt ((B.s * B.b : ℕ) : ℝ))
  have hQ : Expands (fun t => (S t).Q) 0 q1 := by
    simpa [S, scaledBudget, LocalBudget.Q, q1] using (((hBr.add hBG).add hBc).constMul B.Lσ).add hBσ
  have hDG : Expands (fun t => (S t).DG) 0 (tG * B.normHL) := by
    simpa [S, scaledBudget, LocalBudget.DG] using hθG.mulConst B.normHL
  have hκc : Expands (fun t => (S t).κc) 0 ((B.α * ψ) * B.normHL) := by
    simpa [S, scaledBudget, LocalBudget.κc] using
      (((hψ.constMul B.α).mul hθG.addOne).mulConst B.normHL)
  have hτ : Expands (fun t => (S t).τ) 0
      ((B.Ks * B.Lσ) * (B.α * (tG * B.normHL) + (B.α * ψ) * B.normHL)) := by
    simpa [S, scaledBudget, LocalBudget.τ] using
      ((hDG.constMul B.α).add hκc).constMul (B.Ks * B.Lσ)
  have hx := Expands.linear B.ux
  have hcx : Expands (fun t => (S t).cx) 0 (B.ux * 2) := by
    simpa [S, scaledBudget, LocalBudget.cx] using hx.mul ((Expands.constant 2).add hx)
  have hκg : Expands (fun t => (S t).κg) 0 (tg * B.βY) := by
    simpa [S, scaledBudget, LocalBudget.κg] using hθg.mulConst B.βY
  have hκx : Expands (fun t => (S t).κx) 0 ((B.ux * 2) * B.α * B.normY) := by
    simpa [S, scaledBudget, LocalBudget.κx] using
      (hcx.mulConst B.α).mul ((Expands.constant B.normY).add hκg)
  have hAout : Expands (fun t => (S t).Aout) A0
      (B.α * (tg * B.βY) + (B.ux * 2) * B.α * B.normY) := by
    simpa [S, scaledBudget, LocalBudget.Aout, A0] using
      ((Expands.constant A0).add (hκg.constMul B.α)).add hκx
  have hBg : Expands (fun t => (S t).Bg) 0 (tg * B.Tg) := by
    simpa [S, scaledBudget, LocalBudget.Bg] using hθg.mulConst B.Tg
  have hBx : Expands (fun t => (S t).Bx) 0
      (B.ux * B.normXs + (B.ux * B.α) * B.normYtd) := by
    simpa [S, scaledBudget, LocalBudget.Bx] using
      ((hx.mulConst B.normXs).add (((hx.mul hx.addOne).mulConst B.α).mulConst B.normYtd)).add
        ((hcx.mulConst B.α).mul hBg)
  have hBout : Expands (fun t => (S t).Bout) 0 o1 := by
    simpa [S, scaledBudget, LocalBudget.Bout, o1] using (hBg.constMul B.α).add hBx
  have hsum : A0 * (B.Ks * q1) + o1 = B.firstOrderSum uc r1 G1 g1 := by
    unfold A0 q1 o1 tr tG tg LocalBudget.firstOrderSum LocalBudget.E_uA LocalBudget.E_ur
      LocalBudget.E_uARr LocalBudget.E_uG LocalBudget.E_uARG LocalBudget.E_uc
      LocalBudget.E_uσ LocalBudget.E_ug LocalBudget.E_ux
    ring
  have hρ : Expands (fun t => (S t).ρblock) 0 (A0 * (B.Ks * q1) + o1) := by
    simpa only [LocalBudget.ρblock, LocalBudget.epsBound, div_eq_mul_inv,
      zero_mul, mul_zero, zero_add, add_zero, one_mul, mul_one] using!
      (hAout.mul ((hQ.constMul B.Ks).mul hτ.invOneSub)).add hBout
  rw [hsum] at hρ
  exact hρ

/-- The Eq. (12) remainder is bounded in absolute value by `C t²` near zero.
The kernel factors allow input conversions and output stores. Set the conversion
counts and output roundoffs to zero for single-format kernels. -/
theorem rmix_quadratic (B : LocalBudget) (uc : ℝ)
    (qr qG qg cr cG cg : ℕ) (urIn uGIn ugIn urAcc uGAcc ugAcc urOut uGOut ugOut : ℝ) :
    ∃ C ε : ℝ, 0 ≤ C ∧ 0 < ε ∧
      ∀ t : ℝ, |t| < ε →
        |(scaledBudget B uc (kernelFactor qr cr urIn urAcc urOut)
              (kernelFactor qG cG uGIn uGAcc uGOut)
              (kernelFactor qg cg ugIn ugAcc ugOut) t).ρblock
          - t * B.firstOrderSum uc
              ((cr : ℝ) * urIn + (qr : ℝ) * urAcc + urOut)
              ((cG : ℝ) * uGIn + (qG : ℝ) * uGAcc + uGOut)
              ((cg : ℝ) * ugIn + (qg : ℝ) * ugAcc + ugOut)| ≤ C * t ^ 2 := by
  exact (rho_expands B uc (kernelFactor_expands qr cr urIn urAcc urOut)
    (kernelFactor_expands qG cG uGIn uGAcc uGOut)
    (kernelFactor_expands qg cg ugIn ugAcc ugOut)).quadraticBound

end SStep.CASGD.RmixSecondOrder
