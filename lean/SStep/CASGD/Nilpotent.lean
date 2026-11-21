-- SStep/CASGD/Nilpotent.lean

import SStep.CASGD.BlockStructure

/-!
# Nilpotency of the strict block lower triangular part and the finite Neumann sum

Over `Fin (s * b)` with blocks of size `b`, a strict block lower triangular
matrix `L` satisfies `L^s = 0`, so the Neumann series for `(I - L)⁻¹`
terminates at `S_{s-1} = ∑_{k<s} L^k`. The paper uses this for
`N = L_σ α |G_L|`: the inverse in the definition of `K_s` (Eq. (6)) is a finite
sum, and the proof of Theorem 5.6 multiplies the recursion Eq. (20) by it.

## Main results

* `matPow_strictBlockLower_eq_zero`: `(strictBlockLower b M)^s = 0`.
* `strictBlockLower_neumann_resolution`: if `L` is nonnegative and
  `(I - L) w = v`, then `|w| ≤ S_{s-1} |v|` componentwise.

The matrix powers, the Neumann sums, and the resolution with remainder
(`matPow`, `neumannSum`, `neumann_resolution_approx`) are those of the
`LeanFpAnalysis` library. Nilpotency removes the remainder term.

The proof of nilpotency tracks a block gap. A matrix `M` has block gap `g` if
`M_ij ≠ 0` implies `j / b + g ≤ i / b`. Block gaps add under matrix
multiplication and the strict block lower triangular part has block gap `1`, so
its `s`-th power has block gap `s`, which no entry of a matrix with `s` blocks
satisfies.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-- `M` has block gap `g` if every nonzero entry `(i, j)` satisfies
`j / b + g ≤ i / b`, that is, the block of `i` lies at least `g` blocks below
the block of `j`. -/
def BlockGap (b g : ℕ) {N : ℕ} (M : Fin N → Fin N → ℝ) : Prop :=
  ∀ i j : Fin N, M i j ≠ 0 → (j : ℕ) / b + g ≤ (i : ℕ) / b

/-- The identity matrix has block gap `0`. -/
theorem idMatrix_blockGap (b N : ℕ) : BlockGap b 0 (idMatrix N) := by
  intro i j h
  by_cases hij : i = j
  · subst hij; simp
  · simp [idMatrix, hij] at h

/-- The strict block lower triangular part has block gap `1`. -/
theorem strictBlockLower_blockGap (b : ℕ) {N : ℕ} (M : Fin N → Fin N → ℝ) :
    BlockGap b 1 (strictBlockLower b M) := by
  intro i j h
  by_cases hc : (j : ℕ) / b < (i : ℕ) / b
  · omega
  · simp [strictBlockLower, hc] at h

/-- Block gaps add under matrix multiplication. -/
theorem matMul_blockGap {N : ℕ} (b g1 g2 : ℕ) (A B : Fin N → Fin N → ℝ)
    (hA : BlockGap b g1 A) (hB : BlockGap b g2 B) :
    BlockGap b (g1 + g2) (matMul N A B) := by
  intro i j h
  by_contra hcon
  apply h
  simp only [matMul]
  apply Finset.sum_eq_zero
  intro k _
  by_cases hAk : A i k = 0
  · simp [hAk]
  · by_cases hBk : B k j = 0
    · simp [hBk]
    · exfalso
      have h1 := hA i k hAk
      have h2 := hB k j hBk
      omega

/-- The `k`-th power of a matrix with block gap `1` has block gap `k`. The
power `matPow` of the `LeanFpAnalysis` library satisfies `M^(k+1) = M * M^k`. -/
theorem matPow_blockGap {N : ℕ} (b : ℕ) (M : Fin N → Fin N → ℝ)
    (hM : BlockGap b 1 M) : ∀ k, BlockGap b k (matPow N M k) := by
  intro k
  induction k with
  | zero => rw [matPow_zero]; exact idMatrix_blockGap b N
  | succ k ih =>
      rw [matPow_succ]
      have hstep := matMul_blockGap b 1 k M (matPow N M k) hM ih
      rwa [Nat.add_comm] at hstep

/-- **Nilpotency of the strict block lower triangular part.** Over
`Fin (s * b)`,

  `(strictBlockLower b M)^s = 0`.

For `M = L_σ α |G|` this is `N^s = 0` in the proof of Theorem 5.6 (after
Eq. (20)), which makes `(I - N)⁻¹` in Eq. (6) a finite sum. -/
theorem matPow_strictBlockLower_eq_zero (s b : ℕ)
    (M : Fin (s * b) → Fin (s * b) → ℝ) :
    matPow (s * b) (strictBlockLower b M) s = fun _ _ => (0 : ℝ) := by
  have hgap : BlockGap b s (matPow (s * b) (strictBlockLower b M) s) :=
    matPow_blockGap b (strictBlockLower b M) (strictBlockLower_blockGap b M) s
  funext i j
  by_contra hne
  have hle := hgap i j hne
  have hi : (i : ℕ) / b < s := by
    rcases Nat.eq_zero_or_pos b with hb | hb
    · exfalso
      have hsb0 : s * b = 0 := by rw [hb, Nat.mul_zero]
      exact Nat.not_lt_zero _ (Nat.lt_of_lt_of_le i.isLt (le_of_eq hsb0))
    · exact (Nat.div_lt_iff_lt_mul hb).mpr i.isLt
  generalize (i : ℕ) / b = a at hle hi
  generalize (j : ℕ) / b = c at hle
  omega

/-- **Resolution by the finite Neumann sum.**

Let `L = strictBlockLower b M` with `M ≥ 0` entrywise and
`S_{s-1} = ∑_{k<s} L^k`. If `(I - L) w = v`, then

  `|w_i| ≤ ∑_j S_{s-1}(i, j) |v_j|`.

The remainder `L^s |w|` of `neumann_resolution_approx` vanishes by
`matPow_strictBlockLower_eq_zero`. The proof of Theorem 5.6 uses the same
nonnegative finite inverse after Eq. (20), where it is applied to a
componentwise inequality; the hypothesis here is a linear system, and
`strictBlockLower_neumann_resolution_of_le` (`LocalTheorem`) treats the
inequality. -/
theorem strictBlockLower_neumann_resolution (s b : ℕ) (hs : 0 < s)
    (M : Fin (s * b) → Fin (s * b) → ℝ) (hM : ∀ i j, 0 ≤ M i j)
    (v w : Fin (s * b) → ℝ)
    (hsolve : ∀ i, w i - ∑ j : Fin (s * b), strictBlockLower b M i j * w j = v i) :
    ∀ i, |w i| ≤
      ∑ j : Fin (s * b), neumannSum (s * b) (strictBlockLower b M) (s - 1) i j * |v j| := by
  intro i
  have hLnonneg : ∀ a c : Fin (s * b), 0 ≤ strictBlockLower b M a c := by
    intro a c
    by_cases h : (c : ℕ) / b < (a : ℕ) / b
    · simpa [strictBlockLower, h] using hM a c
    · simp [strictBlockLower, h]
  have hres :=
    neumann_resolution_approx (s * b) (strictBlockLower b M) hLnonneg v w (s - 1) hsolve i
  have hsm : (s - 1) + 1 = s := by omega
  rw [hsm, matPow_strictBlockLower_eq_zero s b M] at hres
  simpa using hres

end SStep.CASGD
