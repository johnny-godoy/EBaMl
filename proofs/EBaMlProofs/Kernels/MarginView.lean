import Mathlib
import EBaMlKernels.MarginView
import EBaMlProofs.Kernels.FeatureValues
import EBaMlProofs.LocalExplanations.Multiclass
import EBaMlProofs.LocalExplanations.RoundedRun

/-!
# The Rust kernel K6 of the view of a margin, and its errors

`ebaml_kernels.margin_view` is the Aeneas translation of the Rust function `margin_view` of `rust/kernels`.

* `margin_view_spec`: if the four slices hold at least `bin_count` values, the Rust function does not fail, and it
  returns the difference of the scores and the sum of the deviations of each of the first `bin_count` bins.
  `margin_view_eq` gives `marginView` of the four slices when each slice holds `bin_count` values, which the binding
  checks.
* `difference_error` and `sum_error`: each difference and each sum is one rounding of the exact value, so it is within
  `u` times the size of the exact value, plus half the smallest subnormal.
* `sd_sum_bound_of_le` is the rounded form of Lemma 12 (`sd_sum_bound`): if the exact sum of two deviations is at most
  a rounded sum plus an error, then the rounded sum plus the error bounds the deviation of the difference of the two
  scores, for every correlation of at least `-1`.
* `rust_margin_view_error` puts the three together for each bin of the Rust function.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.MarginView
open EBaMlProofs.Kernels.FeatureValues
open EBaMlProofs.GraphSimplification.FloatOrder
open EBaMlProofs.LocalExplanations.RoundedRun
open FP.Native

namespace EBaMlProofs.Kernels.MarginView

open ebaml_kernels

/-! ## The Rust function computes the Lean kernel -/

/-- The differences of the scores of the bins `bin` to `binCount - 1`. -/
def differencesFrom (winnerScores rivalScores : List Float) (bin binCount : Nat) : List Float :=
  (List.range' bin (binCount - bin)).map fun index => winnerScores[index]! - rivalScores[index]!

/-- The sums of the deviations of the bins `bin` to `binCount - 1`. -/
def sumsFrom (winnerDeviations rivalDeviations : List Float) (bin binCount : Nat) : List Float :=
  (List.range' bin (binCount - bin)).map fun index => winnerDeviations[index]! + rivalDeviations[index]!

theorem get_of_lt {list : List Float} {index : Nat} {value : Float} (hlt : index < list.length)
    (hget : list[index]? = some value) : list[index]! = value := by
  rw [getElem!_pos list index hlt]
  exact Option.some_inj.1 ((List.getElem?_eq_getElem hlt).symm.trans hget)

@[step]
theorem margin_view_loop_spec (winner_scores rival_scores winner_deviations rival_deviations : Slice Float)
    (bin_count : Usize) (scores deviations : alloc.vec.Vec Float) (bin : Usize)
    (hwinner_scores : bin_count.val ≤ winner_scores.length) (hrival_scores : bin_count.val ≤ rival_scores.length)
    (hwinner_deviations : bin_count.val ≤ winner_deviations.length)
    (hrival_deviations : bin_count.val ≤ rival_deviations.length)
    (hbin : bin.val ≤ bin_count.val) (hscores : scores.length = bin.val) (hdeviations : deviations.length = bin.val) :
    margin_view_loop winner_scores rival_scores winner_deviations rival_deviations bin_count scores deviations bin
      ⦃ result =>
        result.1.val = scores.val ++ differencesFrom winner_scores.val rival_scores.val bin.val bin_count.val ∧
        result.2.val = deviations.val ++ sumsFrom winner_deviations.val rival_deviations.val bin.val bin_count.val ⦄ :=
            by
  unfold margin_view_loop
  split
  · step as ⟨winner_score, hwinner_score⟩
    step as ⟨rival_score, hrival_score⟩
    step as ⟨pushed_scores, hpushed_scores⟩
    step as ⟨winner_deviation, hwinner_deviation⟩
    step as ⟨rival_deviation, hrival_deviation⟩
    step as ⟨pushed_deviations, hpushed_deviations⟩
    step as ⟨next_bin, hnext_bin⟩
    step as ⟨result, hresult_scores, hresult_deviations⟩
    · simp only [alloc.vec.Vec.length, hpushed_scores, float_sub_eq, List.length_append, List.length_cons,
        List.length_nil, zero_add]
      scalar_tac
    · simp only [alloc.vec.Vec.length, hpushed_deviations, float_add_eq, List.length_append, List.length_cons,
        List.length_nil, zero_add]
      scalar_tac
    · have hcount : bin_count.val - bin.val = (bin_count.val - (bin.val + 1)) + 1 := by scalar_tac
      have hwinner_score_get : (↑winner_scores : List Float)[bin.val]! = winner_score :=
        get_of_lt (by scalar_tac) (by simp_all)
      have hrival_score_get : (↑rival_scores : List Float)[bin.val]! = rival_score :=
        get_of_lt (by scalar_tac) (by simp_all)
      have hwinner_deviation_get : (↑winner_deviations : List Float)[bin.val]! = winner_deviation :=
        get_of_lt (by scalar_tac) (by simp_all)
      have hrival_deviation_get : (↑rival_deviations : List Float)[bin.val]! = rival_deviation :=
        get_of_lt (by scalar_tac) (by simp_all)
      constructor
      · rw [hresult_scores, hpushed_scores, hnext_bin]
        simp only [differencesFrom, hcount, List.range'_succ, List.map_cons, hwinner_score_get, hrival_score_get,
          float_sub_eq, List.append_assoc, List.cons_append, List.nil_append]
      · rw [hresult_deviations, hpushed_deviations, hnext_bin]
        simp only [sumsFrom, hcount, List.range'_succ, List.map_cons, hwinner_deviation_get,
          hrival_deviation_get, float_add_eq, List.append_assoc, List.cons_append, List.nil_append]
  · have hempty : bin_count.val - bin.val = 0 := by scalar_tac
    simp [differencesFrom, sumsFrom, hempty]
termination_by bin_count.val - bin.val
decreasing_by scalar_decr_tac

/-- The Rust kernel K6 of a margin refines the Lean kernel. If the four slices hold at least `bin_count` values,
`margin_view` does not fail, and it returns the difference of the scores and the sum of the deviations of each of the
first `bin_count` bins, in order. -/
theorem margin_view_spec (winner_scores rival_scores winner_deviations rival_deviations : Slice Float)
    (bin_count : Usize)
    (hwinner_scores : bin_count.val ≤ winner_scores.length) (hrival_scores : bin_count.val ≤ rival_scores.length)
    (hwinner_deviations : bin_count.val ≤ winner_deviations.length)
    (hrival_deviations : bin_count.val ≤ rival_deviations.length) :
    margin_view winner_scores rival_scores winner_deviations rival_deviations bin_count ⦃ result =>
      result.scores.val = differencesFrom winner_scores.val rival_scores.val 0 bin_count.val ∧
      result.deviations.val = sumsFrom winner_deviations.val rival_deviations.val 0 bin_count.val ⦄ := by
  unfold margin_view
  step as ⟨scores, deviations, hscores, hdeviations⟩
  · simp [alloc.vec.Vec.with_capacity]
  · simp [alloc.vec.Vec.with_capacity]
  · simp only [alloc.vec.Vec.with_capacity] at hscores hdeviations
    simpa using ⟨hscores, hdeviations⟩

/-- The pairwise operation of two lists of `binCount` values, from the first bin, is `List.zipWith`. -/
theorem range_map_eq (operation : Float → Float → Float) (first second : List Float) (binCount : Nat)
    (hfirst : first.length = binCount) (hsecond : second.length = binCount) :
    (List.range' 0 (binCount - 0)).map (fun index => operation first[index]! second[index]!) =
      List.zipWith operation first second := by
  apply List.ext_getElem
  · simp [hfirst, hsecond]
  · intro index hleft hright
    simp only [Nat.sub_zero, List.getElem_map, List.getElem_range', Nat.zero_add, List.getElem_zipWith, Nat.one_mul]
    have hlength : index < binCount := by simpa using hleft
    rw [getElem!_pos first index (by omega), getElem!_pos second index (by omega)]

/-- The binding passes four arrays of length `bin_count`, so the Rust kernel K6 of a margin returns `marginView` of
the four slices. -/
theorem margin_view_eq (winner_scores rival_scores winner_deviations rival_deviations : Slice Float)
    (bin_count : Usize)
    (hwinner_scores : winner_scores.length = bin_count.val) (hrival_scores : rival_scores.length = bin_count.val)
    (hwinner_deviations : winner_deviations.length = bin_count.val)
    (hrival_deviations : rival_deviations.length = bin_count.val) :
    margin_view winner_scores rival_scores winner_deviations rival_deviations bin_count ⦃ result =>
      let view := marginView winner_scores.val rival_scores.val winner_deviations.val rival_deviations.val
      result.scores.val = view.scores ∧ result.deviations.val = view.deviations ⦄ :=
  WP.spec_mono (margin_view_spec winner_scores rival_scores winner_deviations rival_deviations bin_count
    (by omega) (by omega) (by omega) (by omega))
    fun result ⟨hscores, hdeviations⟩ => by
      refine ⟨?_, ?_⟩
      · rw [hscores]
        exact range_map_eq (· - ·) _ _ _ (by simpa using hwinner_scores) (by simpa using hrival_scores)
      · rw [hdeviations]
        exact range_map_eq (· + ·) _ _ _ (by simpa using hwinner_deviations) (by simpa using hrival_deviations)

/-! ## The errors of the view -/

/-- A `Float` difference is one rounding of the exact difference: it is within `u` times the size of the exact
difference, plus half the smallest subnormal. -/
theorem difference_error {first second : Float} {firstValue secondValue : ℝ}
    (hfirst : floatValue first = some firstValue) (hsecond : floatValue second = some secondValue)
    (hover : |firstValue - secondValue| < binary64.overflowThreshold) :
    ∃ difference, floatValue (first - second) = some difference ∧
      |difference - (firstValue - secondValue)| ≤
        binary64.unitRoundoff * |firstValue - secondValue| + binary64.minSubnormal / 2 :=
  ⟨_, sub_value hfirst hsecond hover, round_error _⟩

/-- A `Float` sum is one rounding of the exact sum: it is within `u` times the size of the exact sum, plus half the
smallest subnormal. -/
theorem sum_error {first second : Float} {firstValue secondValue : ℝ}
    (hfirst : floatValue first = some firstValue) (hsecond : floatValue second = some secondValue)
    (hover : |firstValue + secondValue| < binary64.overflowThreshold) :
    ∃ sum, floatValue (first + second) = some sum ∧
      |sum - (firstValue + secondValue)| ≤
        binary64.unitRoundoff * |firstValue + secondValue| + binary64.minSubnormal / 2 :=
  ⟨_, add_value hfirst hsecond hover, round_error _⟩

/-- Lemma 12 for a rounded sum. If the exact sum of the deviations `sx` and `sy` is at most `rounded + error`, then
`rounded + error` bounds the deviation of the difference of the two scores, for every correlation `ρ` of at least
`-1`: the variance `sx ^ 2 + sy ^ 2 - 2 ρ sx sy` is at most its square. -/
theorem sd_sum_bound_of_le {sx sy ρ rounded error : ℝ} (hx : 0 ≤ sx) (hy : 0 ≤ sy) (hρ : -1 ≤ ρ)
    (hle : sx + sy ≤ rounded + error) :
    sx ^ 2 + sy ^ 2 - 2 * ρ * sx * sy ≤ (rounded + error) ^ 2 :=
  (EBaMlProofs.LocalExplanations.sd_sum_bound hx hy hρ).trans (pow_le_pow_left₀ (add_nonneg hx hy) hle 2)

/-- The error bound of the Rust kernel K6 of a margin. Let the four slices hold `bin_count` finite values each, the
deviations be at least `0`, and no exact difference or sum reach the overflow threshold. Then, for each bin, the
difference of the scores is within one rounding of the exact difference, and the sum `r` of the deviations is within
one rounding `e` of the exact sum. The deviation of the exact difference is at most `r + e` for every correlation of
at least `-1`. -/
theorem rust_margin_view_error (winner_scores rival_scores winner_deviations rival_deviations : Slice Float)
    (bin_count : Usize)
    (hwinner_scores : winner_scores.length = bin_count.val) (hrival_scores : rival_scores.length = bin_count.val)
    (hwinner_deviations : winner_deviations.length = bin_count.val)
    (hrival_deviations : rival_deviations.length = bin_count.val)
    (winnerScore rivalScore winnerDeviation rivalDeviation : ℕ → ℝ)
    (hwinner_score : ∀ bin < bin_count.val, floatValue winner_scores.val[bin]! = some (winnerScore bin))
    (hrival_score : ∀ bin < bin_count.val, floatValue rival_scores.val[bin]! = some (rivalScore bin))
    (hwinner_deviation : ∀ bin < bin_count.val, floatValue winner_deviations.val[bin]! = some (winnerDeviation bin))
    (hrival_deviation : ∀ bin < bin_count.val, floatValue rival_deviations.val[bin]! = some (rivalDeviation bin))
    (hwinner_nonneg : ∀ bin < bin_count.val, 0 ≤ winnerDeviation bin)
    (hrival_nonneg : ∀ bin < bin_count.val, 0 ≤ rivalDeviation bin)
    (hdifference_small : ∀ bin < bin_count.val,
      |winnerScore bin - rivalScore bin| < binary64.overflowThreshold)
    (hsum_small : ∀ bin < bin_count.val,
      |winnerDeviation bin + rivalDeviation bin| < binary64.overflowThreshold) :
    margin_view winner_scores rival_scores winner_deviations rival_deviations bin_count ⦃ result =>
      result.scores.length = bin_count.val ∧ result.deviations.length = bin_count.val ∧
      ∀ bin < bin_count.val,
        (∃ difference, floatValue result.scores.val[bin]! = some difference ∧
          |difference - (winnerScore bin - rivalScore bin)| ≤
            binary64.unitRoundoff * |winnerScore bin - rivalScore bin| + binary64.minSubnormal / 2) ∧
        ∃ sum, floatValue result.deviations.val[bin]! = some sum ∧
          let error := binary64.unitRoundoff * (winnerDeviation bin + rivalDeviation bin) +
            binary64.minSubnormal / 2
          |sum - (winnerDeviation bin + rivalDeviation bin)| ≤ error ∧
          ∀ ρ : ℝ, -1 ≤ ρ → winnerDeviation bin ^ 2 + rivalDeviation bin ^ 2 -
            2 * ρ * winnerDeviation bin * rivalDeviation bin ≤ (sum + error) ^ 2 ⦄ :=
  WP.spec_mono (margin_view_eq winner_scores rival_scores winner_deviations rival_deviations bin_count
    hwinner_scores hrival_scores hwinner_deviations hrival_deviations)
    fun result ⟨hscores, hdeviations⟩ => by
      have hscores_length : result.scores.length = bin_count.val := by
        simp [alloc.vec.Vec.length, hscores, marginView, hwinner_scores, hrival_scores]
      have hdeviations_length : result.deviations.length = bin_count.val := by
        simp [alloc.vec.Vec.length, hdeviations, marginView, hwinner_deviations, hrival_deviations]
      refine ⟨hscores_length, hdeviations_length, fun bin hbin => ⟨?_, ?_⟩⟩
      · have hentry : result.scores.val[bin]! = winner_scores.val[bin]! - rival_scores.val[bin]! := by
          have hbound : bin < (marginView winner_scores.val rival_scores.val winner_deviations.val
              rival_deviations.val).scores.length := by
            simpa [marginView, hwinner_scores, hrival_scores] using hbin
          rw [hscores, getElem!_pos _ bin hbound]
          simp only [marginView, List.getElem_zipWith]
          rw [getElem!_pos _ bin (by simpa [hwinner_scores] using hbin),
            getElem!_pos _ bin (by simpa [hrival_scores] using hbin)]
        rw [hentry]
        exact difference_error (hwinner_score bin hbin) (hrival_score bin hbin) (hdifference_small bin hbin)
      · have hentry : result.deviations.val[bin]! =
            winner_deviations.val[bin]! + rival_deviations.val[bin]! := by
          have hbound : bin < (marginView winner_scores.val rival_scores.val winner_deviations.val
              rival_deviations.val).deviations.length := by
            simpa [marginView, hwinner_deviations, hrival_deviations] using hbin
          rw [hdeviations, getElem!_pos _ bin hbound]
          simp only [marginView, List.getElem_zipWith]
          rw [getElem!_pos _ bin (by simpa [hwinner_deviations] using hbin),
            getElem!_pos _ bin (by simpa [hrival_deviations] using hbin)]
        rw [hentry]
        obtain ⟨sum, hsum, herror⟩ :=
          sum_error (hwinner_deviation bin hbin) (hrival_deviation bin hbin) (hsum_small bin hbin)
        have hnonneg := add_nonneg (hwinner_nonneg bin hbin) (hrival_nonneg bin hbin)
        rw [abs_of_nonneg hnonneg] at herror
        refine ⟨sum, hsum, herror, fun ρ hρ => ?_⟩
        apply sd_sum_bound_of_le (hwinner_nonneg bin hbin) (hrival_nonneg bin hbin) hρ
        linarith [(abs_le.1 herror).1]

end EBaMlProofs.Kernels.MarginView
