import Mean
import SStep

/-!
# Statement audit with Mean

The round trips check Mean's output against the elaborated declarations.
The authored restatements check the three headline statements directly,
including cases where the renderer retains Lean notation.
-/

set_option maxHeartbeats 2000000

#guard_msgs (drop info) in
#mean_compare SStep.CASGD.RmixSecondOrder.rmix_quadratic
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.RmixSecondOrder.scaledBudget
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.OuterIteration.mixed_precision_local_error_paper
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.OuterIteration.IsComputed.correction
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.KernelParams.ψc_paper
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.LocalBudget.Bc_paper
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.casgd_glm_finite_horizon_mixed_precision_of_smooth
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.FirstOrderSmooth
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.samplePathExpectation
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.DependsOnPrefix
#guard_msgs (drop info) in
#mean_compare SStep.CASGD.paperGlobalDistanceBound

open Lean Elab Command Term Meta

elab "#same_statement " authored:ident " = " release:ident : command =>
  Command.liftTermElabM do
    let left ← realizeGlobalConstNoOverloadWithInfo authored
    let right ← realizeGlobalConstNoOverloadWithInfo release
    let authoredType := (← getConstInfo left).type
    let releaseType := (← getConstInfo right).type
    let equality ← mkEq authoredType releaseType
    let certificate := mkApp (mkLambda `certificate .default equality (mkBVar 0))
      (← mkEqRefl authoredType)
    checkWithKernel certificate
    logInfo m!"Kernel-checked statement equality: {left} = {right}"

namespace SStep.CASGD

open LeanFpAnalysis.FP RmixSecondOrder

Theorem paperEq12 :
  ∀ (B : LocalBudget) (uc : ℝ) (qr qG qg cr cG cg : ℕ)
    (urIn uGIn ugIn urAcc uGAcc ugAcc urOut uGOut ugOut : ℝ),
  there is a real number C such that
    there is a real number ε such that
      (0 ≤ C) and ((0 < ε) and
        (for every real number t:
          if |t| < ε then
            |(scaledBudget B uc (kernelFactor qr cr urIn urAcc urOut)
                  (kernelFactor qG cG uGIn uGAcc uGOut)
                  (kernelFactor qg cg ugIn ugAcc ugOut) t).ρblock
             - t * B.firstOrderSum uc
                 ((cr : ℝ) * urIn + (qr : ℝ) * urAcc + urOut)
                 ((cG : ℝ) * uGIn + (qG : ℝ) * uGAcc + uGOut)
                 ((cg : ℝ) * ugIn + (qg : ℝ) * ugAcc + ugOut)| ≤ C * t ^ 2))
Proof: RmixSecondOrder.rmix_quadratic

#same_statement paperEq12 = RmixSecondOrder.rmix_quadratic

Theorem paperThm56 :
  ∀ {s b n P : ℕ} (D : OuterIteration s b n P) (R : KernelParams) (zmax : ℝ),
    if 0 < s then
    if R.Nonneg then
    if 0 ≤ D.α then
    if (∀ i : Fin (s * b), for all real numbers r and r':
        |D.δ r (D.y i) - D.δ r' (D.y i)| ≤ R.Lσ * |r - r'|) then
    if D.IsExact then
    if D.IsComputed R zmax then
    if (∀ i, |D.zhat i| ≤ zmax) then
    if (D.paperBudget R).τ < 1 then
      (vecNorm2 D.ε ≤ (D.paperBudget R).epsBound) and
      (vecNorm2 (fun k => D.xhat k - D.xs k) ≤ (D.paperBudget R).ρblock)
Proof: OuterIteration.mixed_precision_local_error_paper

#same_statement paperThm56 = OuterIteration.mixed_precision_local_error_paper

Theorem paperEq15 :
  ∀ {n : ℕ} (x0 xstar : Fin n → ℝ) (μ η σg2 χ ρ : ℝ) (batch s M : ℕ),
    let contraction := (1 - μ * η) ^ s
    let ω := (1 + χ) * contraction
    let ν := η * σg2 * (1 - contraction) / (μ * batch)
    let radiusSq := ((1 + χ) * ν + (1 + χ⁻¹) * ρ ^ 2) / (1 - ω)
    paperGlobalDistanceBound x0 xstar μ η σg2 χ ρ batch s M =
      ω ^ M * vecNorm2 (fun i => x0 i - xstar i) ^ 2 + (1 - ω ^ M) * radiusSq
Proof: by
  intros
  unfold paperGlobalDistanceBound paperVarianceNeighborhood
  ring


Theorem paperThm58 :
  ∀ {m n s b P T : ℕ} [NeZero m] (M : ℕ) (hb : 0 < b),
    if 0 < n then if 0 < s then
    ∀ (ℓ δ : ℝ → ℝ → ℝ) (A : Fin m → Fin n → ℝ) (yv : Fin m → ℝ)
      (R : KernelParams) (zmax η μ σ2 χ ρ LF Rad : ℝ),
    if R.Nonneg then
    if M * s ≤ T then
    if 0 < η then if 0 < μ then if 0 < LF then if η ≤ 1 / LF then
    if 0 < χ then if 0 ≤ ρ then if (1 + χ) * (1 - μ * η) ^ s < 1 then
    if (∀ i r, HasDerivAt (fun r => ℓ r (yv i)) (-(δ r (yv i))) r) then
    if (∀ i : Fin m, for all real numbers r and r':
      |δ r (yv i) - δ r' (yv i)| ≤ R.Lσ * |r - r'|) then
    if FirstOrderSmooth (glmObjective ℓ A yv) (glmGradient δ A yv) LF then
    if (∀ x ∈ {x : Fin n → ℝ | vecNorm2 x ≤ Rad},
      ∀ y ∈ {x : Fin n → ℝ | vecNorm2 x ≤ Rad},
      for every real number t: if 0 ≤ t then if t ≤ 1 then
        glmObjective ℓ A yv (fun k => x k + t * (y k - x k)) ≤
          (1 - t) * glmObjective ℓ A yv x + t * glmObjective ℓ A yv y
            - (μ / 2) * t * (1 - t) * vecNorm2 (fun k => y k - x k) ^ 2) then
    ∀ (xstar : Fin n → ℝ),
    if (∀ y, glmObjective ℓ A yv xstar ≤ glmObjective ℓ A yv y) then
    if vecNorm2 xstar < Rad then
    if (∀ x : Fin n → ℝ, vecNorm2 x ≤ Rad → glmSampleVariance δ A yv x ≤ σ2) then
    ∀ (xhat : ℕ → SamplePath T (Fin b → Fin m) → Fin n → ℝ) (x0 : Fin n → ℝ),
    if (∀ ω, xhat 0 ω = x0) then
    if (for every natural number h: if h < M then DependsOnPrefix (h * s) (xhat h)) then
    if (∀ h, h < M → ∀ t, t < s → ∀ ω,
      vecNorm2 (stochasticBlockState
        (fun t => sgdSampleStep η (glmBatchGradient δ A yv b) (h * s + t)) t (xhat h) ω) ≤ Rad) then
    if (∀ h, h < M → ∀ ω, ∃ D : OuterIteration s b n P,
      D.IsSampledBlock δ A yv η hb ω h ∧ D.IsExact ∧ D.x = xhat h ω ∧
        D.xhat = xhat (h + 1) ω ∧ D.IsComputed R zmax ∧ (∀ i, |D.zhat i| ≤ zmax) ∧
        (D.paperBudget R).τ < 1 ∧ (D.paperBudget R).ρblock ≤ ρ) then
      let E := samplePathExpectation T (Fin b → Fin m)
      let finalDistance := expectedSqDist E xhat xstar M
      let finalGap := expectedLossGap E (glmObjective ℓ A yv) xhat xstar M
      let bound := paperGlobalDistanceBound x0 xstar μ η σ2 χ ρ b s M
      (finalDistance ≤ bound) and ((finalGap ≤ (LF / 2) * finalDistance) and
        (finalGap ≤ (LF / 2) * bound))
Proof: casgd_glm_finite_horizon_mixed_precision_of_smooth

#same_statement paperThm58 = casgd_glm_finite_horizon_mixed_precision_of_smooth

end SStep.CASGD
