-- SStep/CASGD/KernelInstances.lean

import SStep.CASGD.LocalModel

/-!
# Kernel factors and collective coefficients attained under the rounding model

The kernel factors `φ_*` and the collective coefficients `κ_AR,*` are symbolic
in Theorem 5.6. This module proves the explicit values that Section 3.2 and
Assumption 5.3 state for kernels whose arithmetic satisfies the rounding model
`fl(x op y) = (x op y)(1 + ϑ)`, `|ϑ| ≤ u`.

* `gamma_eq_gammaQ`, `fl_dotProduct_error_gammaQ`: Eq. (1). One output entry of
  a single-format GEMV or GEMM with a length-`q` reduction satisfies Eq. (2)
  with `φ = γ_q^{(u)}`.
* `convertedKernel_error`, `fl_dotProduct_converted_error`: Eq. (3). With `c`
  operand conversions at unit roundoff `u_BF16` and accumulation at unit
  roundoff `u_32`, the entry satisfies Eq. (2) with
  `φ = γ̄_{q,c} = (1 + u_BF16)^c (1 + γ_q^{(u_32)}) - 1`.
* `kernel_outputStore_error`: an output store at unit roundoff `u_out` changes
  a factor `φ` to `(1 + u_out)(1 + φ) - 1`.
* `ReductionTree`, `ReductionTree.computed_error`,
  `ReductionTree.allReduce_error`: the last sentence of Assumption 5.3. A
  reduction that converts each input once at unit roundoff `u_cast` and applies
  at most `D` rounded additions along each input's path satisfies Eq. (5) with
  `κ_AR = (1 + u_cast)(1 + u)^D - 1`.
* `OuterIteration.marginKernel_of_fl_dotProduct`,
  `OuterIteration.marginAllReduce_of_reductionTree`: the requirements
  `marginKernel` and `marginAllReduce` of `OuterIteration.IsComputed` for a
  margin GEMV and a margin AllReduce of these forms.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-! ## Single-format kernel (Eq. (1), Eq. (2)) -/

/-- The factor `gamma fp q` of the floating-point library is `γ_q^{(u)}` of
Eq. (1) with `u = fp.u`. -/
theorem gamma_eq_gammaQ (fp : FPModel) (q : ℕ) : gamma fp q = gammaQ q fp.u := rfl

/-- **Length-`q` inner product** (Eq. (1)).

If `q u < 1`, the inner product accumulated left to right in the model `fp`
with unit roundoff `u` satisfies

  `|fl_u(xᵀw) - xᵀw| ≤ γ_q^{(u)} |x|ᵀ|w|`.

An output entry of a GEMV or GEMM is such an inner product of a row of `X` and
a column of `W`, so a single-format kernel with a length-`q` reduction
satisfies Eq. (2) with `φ = γ_q^{(u)}`. -/
theorem fl_dotProduct_error_gammaQ (fp : FPModel) (q : ℕ) (x w : Fin q → ℝ)
    (hq : (q : ℝ) * fp.u < 1) :
    |fl_dotProduct fp q x w - ∑ k : Fin q, x k * w k| ≤
      gammaQ q fp.u * ∑ k : Fin q, |x k| * |w k| :=
  dotProduct_error_bound fp q x w hq

/-! ## Converted operands and output store (Eq. (3)) -/

/-- Product of two scalars with relative errors `a` and `a'`: the error of the
product has the factor `(1 + a)(1 + a') - 1`, and the product of the absolute
values grows by at most `(1 + a)(1 + a')`. -/
private theorem abs_mul_sub_mul_le {a a' x w x' w' : ℝ}
    (hx : |x' - x| ≤ a * |x|) (hw : |w' - w| ≤ a' * |w|) :
    |x' * w' - x * w| ≤ ((1 + a) * (1 + a') - 1) * (|x| * |w|) ∧
      |x'| * |w'| ≤ (1 + a) * (1 + a') * (|x| * |w|) := by
  have h1 : |x' - x| * |w' - w| ≤ a * |x| * (a' * |w|) :=
    mul_le_mul hx hw (abs_nonneg _) ((abs_nonneg _).trans hx)
  have h2 : |x| * |w' - w| ≤ |x| * (a' * |w|) := mul_le_mul_of_nonneg_left hw (abs_nonneg _)
  have h3 : |x' - x| * |w| ≤ a * |x| * |w| := mul_le_mul_of_nonneg_right hx (abs_nonneg _)
  have hx' : |x'| ≤ (1 + a) * |x| := by linarith [abs_sub_abs_le_abs_sub x' x]
  have hw' : |w'| ≤ (1 + a') * |w| := by linarith [abs_sub_abs_le_abs_sub w' w]
  constructor
  · have h := abs_add_three ((x' - x) * (w' - w)) (x * (w' - w)) ((x' - x) * w)
    rw [show (x' - x) * (w' - w) + x * (w' - w) + (x' - x) * w = x' * w' - x * w by ring] at h
    simp only [abs_mul] at h
    linarith
  · calc
      |x'| * |w'| ≤ (1 + a) * |x| * ((1 + a') * |w|) :=
        mul_le_mul hx' hw' (abs_nonneg _) ((abs_nonneg _).trans hx')
      _ = (1 + a) * (1 + a') * (|x| * |w|) := by ring

/-- **Kernel entry with converted operands** (Eq. (3)).

Let `x'`, `w'` be the operands after conversion at kernel entry, with
`|x' - x| ≤ a |x|` and `|w' - w| ≤ a' |w|` componentwise and
`(1 + a)(1 + a') ≤ (1 + u_BF16)^c` (`u16` stands for `u_BF16`). The count `c`
is the number of converted operands: `c = 0` with `a = a' = 0` when both
operands are already stored in the narrow format, `c = 1` with one of `a`, `a'`
equal to `u_BF16` and the other `0`, and `c = 2` with `a = a' = u_BF16`. If the
output satisfies `|out - x'ᵀw'| ≤ γ |x'|ᵀ|w'|` with `γ ≥ 0`, then

  `|out - xᵀw| ≤ ((1 + u_BF16)^c (1 + γ) - 1) |x|ᵀ|w|`.

The conversion bounds and the bound on `out` are hypotheses. -/
theorem convertedKernel_error {q : ℕ} (x w x' w' : Fin q → ℝ) (a a' u16 γ out : ℝ) (c : ℕ)
    (hγ : 0 ≤ γ) (hc : (1 + a) * (1 + a') ≤ (1 + u16) ^ c)
    (hx : ∀ k, |x' k - x k| ≤ a * |x k|) (hw : ∀ k, |w' k - w k| ≤ a' * |w k|)
    (hout : |out - ∑ k : Fin q, x' k * w' k| ≤ γ * ∑ k : Fin q, |x' k| * |w' k|) :
    |out - ∑ k : Fin q, x k * w k| ≤
      ((1 + u16) ^ c * (1 + γ) - 1) * ∑ k : Fin q, |x k| * |w k| := by
  have hS : 0 ≤ ∑ k : Fin q, |x k| * |w k| :=
    Finset.sum_nonneg fun k _ => mul_nonneg (abs_nonneg _) (abs_nonneg _)
  have h1 : |∑ k : Fin q, x' k * w' k - ∑ k : Fin q, x k * w k| ≤
      ((1 + a) * (1 + a') - 1) * ∑ k : Fin q, |x k| * |w k| := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    exact (Finset.abs_sum_le_sum_abs _ _).trans
      (Finset.sum_le_sum fun k _ => (abs_mul_sub_mul_le (hx k) (hw k)).1)
  have h2 : ∑ k : Fin q, |x' k| * |w' k| ≤
      (1 + a) * (1 + a') * ∑ k : Fin q, |x k| * |w k| := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun k _ => (abs_mul_sub_mul_le (hx k) (hw k)).2
  have h3 := abs_sub_le out (∑ k : Fin q, x' k * w' k) (∑ k : Fin q, x k * w k)
  have h4 := mul_le_mul_of_nonneg_left h2 hγ
  have h5 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hc hS)
    (by linarith : (0 : ℝ) ≤ 1 + γ)
  linarith

/-- **BF16 inputs with FP32 accumulation** (Eq. (3)).

With the converted operands of `convertedKernel_error` and the inner product
accumulated in the model `fp32` with `q u_32 < 1`,

  `|fl_32(x'ᵀw') - xᵀw| ≤ γ̄_{q,c} |x|ᵀ|w|`,
  `γ̄_{q,c} = (1 + u_BF16)^c (1 + γ_q^{(u_32)}) - 1`.

For `c = 2` this is the bound of `bf16_fp32_dotProduct_error` with `|x'|ᵀ|w'|`
bounded by `(1 + u_BF16)² |x|ᵀ|w|`. -/
theorem fl_dotProduct_converted_error (fp32 : FPModel) {q : ℕ} (x w x' w' : Fin q → ℝ)
    (a a' u16 : ℝ) (c : ℕ) (hc : (1 + a) * (1 + a') ≤ (1 + u16) ^ c)
    (hx : ∀ k, |x' k - x k| ≤ a * |x k|) (hw : ∀ k, |w' k - w k| ≤ a' * |w k|)
    (hq : (q : ℝ) * fp32.u < 1) :
    |fl_dotProduct fp32 q x' w' - ∑ k : Fin q, x k * w k| ≤
      ((1 + u16) ^ c * (1 + gammaQ q fp32.u) - 1) * ∑ k : Fin q, |x k| * |w k| :=
  convertedKernel_error x w x' w' a a' u16 _ _ c (gamma_nonneg fp32 hq) hc hx hw
    (dotProduct_error_bound fp32 q x' w' hq)

/-- **Narrower output store** (Section 3.2, after Eq. (3)).

If a kernel entry satisfies `|out - xᵀw| ≤ φ |x|ᵀ|w|` and is then stored as
`out'` with `|out' - out| ≤ u_out |out|`, `u_out ≥ 0`, then

  `|out' - xᵀw| ≤ ((1 + u_out)(1 + φ) - 1) |x|ᵀ|w|`.

With `φ = γ̄_{q,c}` this is the factor `(1 + u_out)(1 + γ̄_{q,c}) - 1`. -/
theorem kernel_outputStore_error {q : ℕ} (x w : Fin q → ℝ) (φ uout out out' : ℝ)
    (huout : 0 ≤ uout)
    (hout : |out - ∑ k : Fin q, x k * w k| ≤ φ * ∑ k : Fin q, |x k| * |w k|)
    (hstore : |out' - out| ≤ uout * |out|) :
    |out' - ∑ k : Fin q, x k * w k| ≤
      ((1 + uout) * (1 + φ) - 1) * ∑ k : Fin q, |x k| * |w k| := by
  have he : |∑ k : Fin q, x k * w k| ≤ ∑ k : Fin q, |x k| * |w k| :=
    (Finset.abs_sum_le_sum_abs _ _).trans_eq (Finset.sum_congr rfl fun k _ => abs_mul _ _)
  have h1 := abs_sub_abs_le_abs_sub out (∑ k : Fin q, x k * w k)
  have h2 := abs_sub_le out' out (∑ k : Fin q, x k * w k)
  have h3 : uout * |out| ≤ uout * ((1 + φ) * ∑ k : Fin q, |x k| * |w k|) :=
    mul_le_mul_of_nonneg_left (by linarith) huout
  linarith

/-! ## Reduction trees (Assumption 5.3) -/

/-- A reduction order over inputs indexed by `ι`: a binary tree whose leaves
are inputs and whose internal nodes are additions of two partial sums. -/
inductive ReductionTree (ι : Type) where
  /-- The input with index `p`. -/
  | leaf : ι → ReductionTree ι
  /-- The sum of two partial sums. -/
  | node : ReductionTree ι → ReductionTree ι → ReductionTree ι

namespace ReductionTree

variable {ι : Type}

/-- The largest number of additions on a path from an input to the root. -/
def depth : ReductionTree ι → ℕ
  | leaf _ => 0
  | node l r => max l.depth r.depth + 1

/-- The inputs of the reduction, from left to right. -/
def leaves : ReductionTree ι → List ι
  | leaf p => [p]
  | node l r => l.leaves ++ r.leaves

/-- The computed value of the reduction of the inputs `v`: each input is
converted to the collective format by `cast`, and each node is one rounded
addition in the model `fp`. -/
def computed (fp : FPModel) (cast : ℝ → ℝ) (v : ι → ℝ) : ReductionTree ι → ℝ
  | leaf p => cast (v p)
  | node l r => fp.fl_add (computed fp cast v l) (computed fp cast v r)

/-- The sum over the leaves is bounded by the sum of the absolute values. -/
private theorem abs_sum_leaves_le (v : ι → ℝ) (t : ReductionTree ι) :
    |(t.leaves.map v).sum| ≤ (t.leaves.map fun p => |v p|).sum := by
  induction t with
  | leaf p => simp [leaves]
  | node l r ihl ihr =>
    simp only [leaves, List.map_append, List.sum_append]
    exact (abs_add_le _ _).trans (add_le_add ihl ihr)

/-- **Error of a reduction** (Assumption 5.3, last sentence).

Let the conversion satisfy `|cast x - x| ≤ u_cast |x|` for all `x` (a
hypothesis), let every addition satisfy the rounding model with unit roundoff
`u = fp.u`, and let `D` be at least the depth of the tree, so that at most `D`
rounded additions lie on each input's path. Then the computed value `ŝ` of the
sum `∑ v_p` over the leaves satisfies

  `|ŝ - ∑ v_p| ≤ ((1 + u_cast)(1 + u)^D - 1) ∑ |v_p|`.

With `D = t.depth` this is the bound for the tree's own depth. -/
theorem computed_error (fp : FPModel) (cast : ℝ → ℝ) (ucast : ℝ)
    (hcast : ∀ x, |cast x - x| ≤ ucast * |x|) (v : ι → ℝ) (t : ReductionTree ι) (D : ℕ)
    (hD : t.depth ≤ D) :
    |t.computed fp cast v - (t.leaves.map v).sum| ≤
      ((1 + ucast) * (1 + fp.u) ^ D - 1) * (t.leaves.map fun p => |v p|).sum := by
  have hu := fp.u_nonneg
  have hucast : 0 ≤ ucast := by simpa using (abs_nonneg _).trans (hcast 1)
  induction t generalizing D with
  | leaf p =>
    have hpow : 1 ≤ (1 + fp.u) ^ D := one_le_pow₀ (by linarith)
    have hκ : ucast ≤ (1 + ucast) * (1 + fp.u) ^ D - 1 := by nlinarith
    simpa [computed, leaves] using
      (hcast (v p)).trans (mul_le_mul_of_nonneg_right hκ (abs_nonneg _))
  | node l r ihl ihr =>
    simp only [depth] at hD
    obtain ⟨D', rfl⟩ : ∃ D', D = D' + 1 := ⟨D - 1, by omega⟩
    have hl := ihl D' (by omega)
    have hr := ihr D' (by omega)
    have hel := abs_sum_leaves_le v l
    have her := abs_sum_leaves_le v r
    obtain ⟨δ, hδ, hadd⟩ := fp.model_add (l.computed fp cast v) (r.computed fp cast v)
    simp only [computed, leaves, List.map_append, List.sum_append, hadd]
    generalize l.computed fp cast v = cl, r.computed fp cast v = cr,
      (l.leaves.map v).sum = el, (r.leaves.map v).sum = er,
      (l.leaves.map fun p => |v p|).sum = Sl, (r.leaves.map fun p => |v p|).sum = Sr
      at hl hr hel her ⊢
    generalize hκ : (1 + ucast) * (1 + fp.u) ^ D' - 1 = κ at hl hr
    have hce : |cl + cr - (el + er)| ≤ κ * (Sl + Sr) := by
      rw [show cl + cr - (el + er) = (cl - el) + (cr - er) by ring]
      linarith [abs_add_le (cl - el) (cr - er)]
    have hc : |cl + cr| ≤ (1 + κ) * (Sl + Sr) := by
      linarith [abs_sub_abs_le_abs_sub (cl + cr) (el + er), abs_add_le el er]
    calc
      |(cl + cr) * (1 + δ) - (el + er)|
          = |(cl + cr - (el + er)) + δ * (cl + cr)| := by ring_nf
      _ ≤ |cl + cr - (el + er)| + |δ| * |cl + cr| :=
          (abs_add_le _ _).trans_eq (by rw [abs_mul])
      _ ≤ κ * (Sl + Sr) + fp.u * ((1 + κ) * (Sl + Sr)) :=
          add_le_add hce (mul_le_mul hδ hc (abs_nonneg _) hu)
      _ = ((1 + ucast) * (1 + fp.u) ^ (D' + 1) - 1) * (Sl + Sr) := by
          rw [← hκ, pow_succ]; ring

/-- **Collective coefficient of a tree reduction** (Assumption 5.3, Eq. (5)).

If the leaves of the tree are the ranks `0, …, P - 1`, each exactly once (a
hypothesis), then under the hypotheses of `computed_error` the reduction of
the rank-local values `v_p` satisfies Eq. (5),

  `|ŝ - ∑_p v_p| ≤ κ_AR ∑_p |v_p|`, `κ_AR = (1 + u_cast)(1 + u)^D - 1`. -/
theorem allReduce_error {P : ℕ} (fp : FPModel) (cast : ℝ → ℝ) (ucast : ℝ)
    (hcast : ∀ x, |cast x - x| ≤ ucast * |x|) (v : Fin P → ℝ) (t : ReductionTree (Fin P))
    (hperm : t.leaves.Perm (List.finRange P)) (D : ℕ) (hD : t.depth ≤ D) :
    |t.computed fp cast v - ∑ p : Fin P, v p| ≤
      ((1 + ucast) * (1 + fp.u) ^ D - 1) * ∑ p : Fin P, |v p| := by
  have h := t.computed_error fp cast ucast hcast v D hD
  rwa [(hperm.map v).sum_eq, (hperm.map _).sum_eq, ← Fin.sum_univ_def,
    ← Fin.sum_univ_def] at h

end ReductionTree

/-! ## Requirements of `OuterIteration.IsComputed` -/

/-- A sum over the columns owned by rank `p`, written with the mask
`rk k = p`, equals the sum over an enumeration `col` of those columns. -/
private theorem sum_mask_eq_sum_local {n P m : ℕ} (rk : Fin n → Fin P) (p : Fin P)
    (col : Fin m → Fin n) (hinj : Function.Injective col)
    (hcol : ∀ k, rk k = p ↔ ∃ l, col l = k) (f : Fin n → ℝ) :
    (∑ k : Fin n, if rk k = p then f k else 0) = ∑ l : Fin m, f (col l) := by
  rw [← Finset.sum_filter, ← Finset.sum_image (s := Finset.univ) (g := col)
    fun _ _ _ _ h => hinj h]
  refine Finset.sum_congr ?_ fun _ _ => rfl
  ext k
  simp [hcol]

namespace OuterIteration

variable {s b n P : ℕ} (D : OuterIteration s b n P)

/-- **Margin GEMV under the rounding model** (`IsComputed.marginKernel`).

Rank `p` owns `n_loc(p) = nloc p` columns, enumerated by the injective map
`col p` whose range is `{k | rk k = p}` (hypotheses). Entry `i` of the
rank-local margin is the inner product of length `n_loc(p)`, accumulated in the
model `fp`, of the converted row `Yc i` of the stored slab and the converted
weights `xc` on the columns of rank `p`, where `|Yc - Ỹ| ≤ a |Ỹ|`,
`|xc - x| ≤ a' |x|`, and `(1 + a)(1 + a') ≤ (1 + u_BF16)^c` as in
`convertedKernel_error`. If `n_loc(p) u < 1` and
`γ̄_{n_loc(p),c} = (1 + u_BF16)^c (1 + γ_{n_loc(p)}^{(u)}) - 1 ≤ φ_r` for every
rank, then the requirement `marginKernel` of `OuterIteration.IsComputed` holds.

For a single-format kernel, `c = 0`, `a = a' = 0`, `Yc = Ỹ`, `xc = x`, and the
condition on `φ_r` is `γ_{n_loc(p)}^{(u)} ≤ φ_r` (Eq. (1)). The requirements
`gramKernel` and `descentKernel` follow in the same way from
`fl_dotProduct_converted_error`, with reduction lengths `n_loc(p)` and `sb`. -/
theorem marginKernel_of_fl_dotProduct (R : KernelParams) (fp : FPModel) (nloc : Fin P → ℕ)
    (col : ∀ p, Fin (nloc p) → Fin n) (hinj : ∀ p, Function.Injective (col p))
    (hcol : ∀ p k, D.rk k = p ↔ ∃ l, col p l = k)
    (Yc : Fin (s * b) → Fin n → ℝ) (xc : Fin n → ℝ) (a a' u16 : ℝ) (c : ℕ)
    (hc : (1 + a) * (1 + a') ≤ (1 + u16) ^ c)
    (hY : ∀ i k, |Yc i k - D.Yt i k| ≤ a * |D.Yt i k|)
    (hx : ∀ k, |xc k - D.x k| ≤ a' * |D.x k|)
    (hq : ∀ p, (nloc p : ℝ) * fp.u < 1)
    (hφ : ∀ p, (1 + u16) ^ c * (1 + gammaQ (nloc p) fp.u) - 1 ≤ R.φr)
    (hv : ∀ p i, D.v p i =
      fl_dotProduct fp (nloc p) (fun l => Yc i (col p l)) (fun l => xc (col p l))) :
    ∀ p i,
      |D.v p i - ∑ k : Fin n, (if D.rk k = p then D.Yt i k * D.x k else 0)| ≤
        R.φr * ∑ k : Fin n, (if D.rk k = p then |D.Yt i k| * |D.x k| else 0) := by
  intro p i
  rw [hv, sum_mask_eq_sum_local D.rk p (col p) (hinj p) (hcol p) fun k => D.Yt i k * D.x k,
    sum_mask_eq_sum_local D.rk p (col p) (hinj p) (hcol p) fun k => |D.Yt i k| * |D.x k|]
  exact (fl_dotProduct_converted_error fp _ _ _ _ a a' u16 c hc (fun l => hY i (col p l))
    (fun l => hx (col p l)) (hq p)).trans (mul_le_mul_of_nonneg_right (hφ p)
      (Finset.sum_nonneg fun l _ => mul_nonneg (abs_nonneg _) (abs_nonneg _)))

/-- **Margin AllReduce under the rounding model** (`IsComputed.marginAllReduce`).

If every entry of `r̂` is the computed value of one reduction tree over the
ranks applied to the rank-local margins `v_p`, under the hypotheses of
`ReductionTree.allReduce_error` with depth bound `Dr`, and
`(1 + u_cast)(1 + u)^Dr - 1 ≤ κ_{AR,r}`, then the requirement `marginAllReduce`
of `OuterIteration.IsComputed` holds. The requirement `gramAllReduce` follows
in the same way, entry by entry. -/
theorem marginAllReduce_of_reductionTree (R : KernelParams) (fp : FPModel) (cast : ℝ → ℝ)
    (ucast : ℝ) (hcast : ∀ x, |cast x - x| ≤ ucast * |x|) (t : ReductionTree (Fin P))
    (hperm : t.leaves.Perm (List.finRange P)) (Dr : ℕ) (hD : t.depth ≤ Dr)
    (hκ : (1 + ucast) * (1 + fp.u) ^ Dr - 1 ≤ R.κr)
    (hr : ∀ i, D.rhat i = t.computed fp cast fun p => D.v p i) :
    ∀ i, |D.rhat i - ∑ p : Fin P, D.v p i| ≤ R.κr * ∑ p : Fin P, |D.v p i| := fun i =>
  hr i ▸ (t.allReduce_error fp cast ucast hcast _ hperm Dr hD).trans
    (mul_le_mul_of_nonneg_right hκ (Finset.sum_nonneg fun _ _ => abs_nonneg _))

end OuterIteration

end SStep.CASGD
