import Mathlib
import EBaMlKernels.RobustScores
import EBaMlProofs.Kernels.Rust
import EBaMlProofs.LocalExplanations.RobustScores

/-!
# The Rust kernel K2 refines the Lean kernel K2

`ebaml_kernels.robust_scores` is the Aeneas translation of the Rust function `robust_scores` of `rust/kernels`. The
theorem `robust_scores_spec` says that the Rust function does not fail when both slices hold at least `bin_count`
values, and that it returns the robust score `robustScore` of each of the first `bin_count` bins. The binding
`rust/binding` passes two arrays of length `bin_count`, so the precondition holds for every call from Python, and
`robust_scores_eq` gives `robustScores` of the two slices.

`rust_robust_scores_error` then carries `robustScore_float_error` of `EBaMlProofs.LocalExplanations.RobustScores` over
to the Rust code: each score is within two roundings of the robust score at `ℝ`.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.RobustScores
open EBaMlProofs.LocalExplanations.RobustScores
open FP.Native

namespace EBaMlProofs.Kernels.RobustScores

open ebaml_kernels

/-- The robust score of each bin from `first` to `binCount - 1`, read from the two lists. -/
def scoresFrom (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (first binCount : Nat) :
    List Float :=
  (List.range' first
      (binCount - first)).map fun bin => robustScore sign deviationWeight towardsOutcome scores[bin]! deviations[bin]!

@[step]
theorem robust_score_spec (sign deviationWeight : Float) (towards_outcome : Bool) (score deviation : Float) :
    robust_score sign deviationWeight towards_outcome score deviation ⦃ result =>
      result = robustScore sign deviationWeight towards_outcome score deviation ⦄ := by
  unfold robust_score robustScore
  cases towards_outcome <;> simp [HSub.hSub, Sub.sub, HAdd.hAdd, Add.add, HMul.hMul, Mul.mul]

@[step]
theorem robust_scores_loop_spec (scores deviations : Slice Float) (bin_count : Usize) (sign deviationWeight : Float)
    (towards_outcome : Bool) (robust : alloc.vec.Vec Float) (bin : Usize)
    (hscores : bin_count.val ≤ scores.length) (hdeviations : bin_count.val ≤ deviations.length)
    (hbin : bin.val ≤ bin_count.val) (hrobust : robust.length = bin.val) :
    robust_scores_loop scores deviations bin_count sign deviationWeight towards_outcome robust bin ⦃ result =>
      result.val = robust.val ++ scoresFrom sign deviationWeight towards_outcome scores.val deviations.val bin.val
          bin_count.val ⦄ :=
          by
  unfold robust_scores_loop
  split
  · step as ⟨score, hscore⟩
    step as ⟨deviation, hdeviation⟩
    step as ⟨value, hvalue⟩
    step as ⟨pushed, hpushed⟩
    step as ⟨next_bin, hnext_bin⟩
    step as ⟨result, hresult⟩
    · simp only [alloc.vec.Vec.length, hpushed, List.length_append, List.length_cons, List.length_nil, zero_add]
      scalar_tac
    · rw [hresult, hpushed, hnext_bin]
      have hcount : bin_count.val - bin.val = (bin_count.val - (bin.val + 1)) + 1 := by scalar_tac
      have hscore_get : (↑scores : List Float)[bin.val]! = score := by
        have hbound : bin.val < (↑scores : List Float).length := by scalar_tac
        simp_all [getElem!_pos]
      have hdeviation_get : (↑deviations : List Float)[bin.val]! = deviation := by
        have hbound : bin.val < (↑deviations : List Float).length := by scalar_tac
        simp_all [getElem!_pos]
      simp only [scoresFrom, hcount, List.range'_succ, List.map_cons, hscore_get, hdeviation_get, hvalue,
        List.append_assoc, List.cons_append, List.nil_append]
  · have hempty : bin_count.val - bin.val = 0 := by scalar_tac
    simp [scoresFrom, hempty]
termination_by bin_count.val - bin.val
decreasing_by scalar_decr_tac

/-- The Rust kernel K2 refines the Lean kernel K2. If both slices hold at least `bin_count` values, `robust_scores`
does not fail (no overflow, no index out of bounds, no failed push), and it returns the robust score of each of the
first `bin_count` bins, in order. -/
theorem robust_scores_spec (scores deviations : Slice Float) (bin_count : Usize) (sign deviationWeight : Float)
    (towards_outcome : Bool)
    (hscores : bin_count.val ≤ scores.length) (hdeviations : bin_count.val ≤ deviations.length) :
    robust_scores scores deviations bin_count sign deviationWeight towards_outcome ⦃ result =>
      result.val = scoresFrom sign deviationWeight towards_outcome scores.val deviations.val 0 bin_count.val ⦄ := by
  unfold robust_scores
  step as ⟨result, hresult⟩
  · simp [alloc.vec.Vec.with_capacity]
  · rw [hresult]
    simp [alloc.vec.Vec.with_capacity]

/-- When both lists have `binCount` values, the robust scores from the first bin are `robustScores` of the lists. -/
theorem scoresFrom_eq (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (binCount : Nat)
    (hscores : scores.length = binCount) (hdeviations : deviations.length = binCount) :
    scoresFrom sign deviationWeight towardsOutcome scores deviations 0 binCount = robustScores sign deviationWeight
        towardsOutcome scores deviations
        := by
  apply List.ext_getElem
  · simp [scoresFrom, robustScores, hscores, hdeviations]
  · intro index hleft hright
    simp only [scoresFrom, Nat.sub_zero, List.getElem_map, List.getElem_range', Nat.zero_add, robustScores,
      List.getElem_zipWith]
    have hlength : index < binCount := by simpa [scoresFrom] using hleft
    rw [Nat.one_mul, getElem!_pos scores index (by omega), getElem!_pos deviations index (by omega)]

/-- The binding passes two arrays of length `bin_count`, so the Rust kernel K2 returns `robustScores` of the two
slices. -/
theorem robust_scores_eq (scores deviations : Slice Float) (bin_count : Usize) (sign deviationWeight : Float)
    (towards_outcome : Bool)
    (hscores : scores.length = bin_count.val) (hdeviations : deviations.length = bin_count.val) :
    robust_scores scores deviations bin_count sign deviationWeight towards_outcome ⦃ result =>
      result.val = robustScores sign deviationWeight towards_outcome scores.val deviations.val ⦄ :=
  WP.spec_mono (robust_scores_spec scores deviations bin_count sign deviationWeight towards_outcome (by omega)
      (by omega))
    fun result hresult => by
      rw [hresult]
      exact scoresFrom_eq _ _ _ _ _ _ (by simpa using hscores) (by simpa using hdeviations)

/-- The error bound of `robustScore_float_error` holds for each score of the Rust kernel K2: each score is within
half a unit in the last place of the product `deviationWeight * deviation`, plus half a unit in the last place of the
rounded sum or
difference, of the robust score at `ℝ`. -/
theorem rust_robust_scores_error (scores deviations : Slice Float) (bin_count : Usize) (sign deviationWeight : Float)
    (towards_outcome : Bool) {signValue deviationWeightValue : ℝ}
    (hscores : bin_count.val ≤ scores.length) (hdeviations : bin_count.val ≤ deviations.length)
    (hsign : floatValue sign = some signValue) (hcases : signValue = 1 ∨ signValue = -1)
    (hweight : floatValue deviationWeight = some deviationWeightValue)
    (scoreValues deviationValues : ℕ → ℝ)
    (hscoreValues : ∀ bin < bin_count.val, floatValue scores.val[bin]! = some (scoreValues bin))
    (hdeviationValues : ∀ bin < bin_count.val, floatValue deviations.val[bin]! = some (deviationValues bin))
    (hproduct : ∀ bin < bin_count.val,
      |deviationWeightValue * deviationValues bin| < FP.IEEE.binary64.overflowThreshold)
    (hresult : ∀ bin < bin_count.val, |combine towards_outcome (signValue * scoreValues bin)
      (FP.IEEE.binary64.roundFinite
          (deviationWeightValue * deviationValues bin))| < FP.IEEE.binary64.overflowThreshold) :
    robust_scores scores deviations bin_count sign deviationWeight towards_outcome ⦃ result =>
      result.length = bin_count.val ∧
      ∀ bin < bin_count.val, ∃ value, floatValue result.val[bin]! = some value ∧
        |value - robustScore signValue deviationWeightValue towards_outcome (scoreValues bin) (deviationValues bin)| ≤
          FP.IEEE.binary64.quantum (deviationWeightValue * deviationValues bin) / 2 +
            FP.IEEE.binary64.quantum (combine towards_outcome (signValue * scoreValues bin)
              (FP.IEEE.binary64.roundFinite (deviationWeightValue * deviationValues bin))) / 2 ⦄ :=
  WP.spec_mono (robust_scores_spec scores deviations bin_count sign deviationWeight towards_outcome hscores hdeviations)
    fun result hresult' => by
      have hlength : result.length = bin_count.val := by simp [alloc.vec.Vec.length, hresult', scoresFrom]
      refine ⟨hlength, fun bin hbin => ?_⟩
      have hentry : result.val[bin]! =
          robustScore sign deviationWeight towards_outcome scores.val[bin]! deviations.val[bin]! := by
        have hbound : bin <
            (scoresFrom sign deviationWeight towards_outcome scores.val deviations.val 0 bin_count.val).length := by
          simpa [scoresFrom] using hbin
        rw [hresult', getElem!_pos _ bin hbound]
        simp [scoresFrom]
      rw [hentry]
      exact robustScore_float_error towards_outcome hsign hcases hweight (hscoreValues bin hbin)
        (hdeviationValues bin hbin) (hproduct bin hbin) (hresult bin hbin)

end EBaMlProofs.Kernels.RobustScores
