import EBaMlProofs.Kernels.ThresholdCertified
import EBaMlProofs.Kernels.GainTable
import EBaMlProofs.Kernels.CoverPruneMinimal

/-!
# The hypotheses of the kernel theorems can hold together

A theorem whose hypotheses contradict each other is true and says nothing. This file applies the theorems with the
most hypotheses to one small input each. Each result has no hypothesis, so the hypotheses of the applied theorem hold
for that input.

* `change_witness` and `sufficient_witness` apply `rust_change` and `rust_sufficient` (K3 and K4). The Rust function
  certifies its answer for the input, so the premise `certified = true` holds too.
* `gain_table_witness` applies `rust_gain_table_error` (K6).
* `cover_check_witness` applies `rust_cover_check_certified` (K7), also with a certified answer.
* `prune_cover_witness` applies `rust_prune_cover_minimal` (K8). The picks pass the test, and the kernel removes one.

The numbers of the inputs are whole numbers, and rounding does not change them (`round_whole`). So the run at `Rounded`
is a computation with integers (`whole_add`, `whole_le`). The kernel of Lean computes the run at `Float`.
-/

open Aeneas Aeneas.Std Result ebaml_kernels
open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch EBaMlKernels.CoverCheck EBaMlKernels.CoverPrune
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedSearch
open EBaMlProofs.LocalExplanations.ThresholdModel EBaMlProofs.LocalExplanations.FloatSearch
open EBaMlProofs.LocalExplanations.FloatLowest EBaMlProofs.LocalExplanations.FloatValues
open EBaMlProofs.LocalExplanations.RoundedCertified
open EBaMlProofs.Kernels.ThresholdSearch EBaMlProofs.Kernels.ThresholdCertified
open EBaMlProofs.Kernels.CoverCheckError EBaMlProofs.Kernels.CoverPruneMinimal
open EBaMlProofs.Kernels.FeatureValues (Bounds)
open FP.Native

namespace EBaMlProofs.Kernels.Witnesses

noncomputable section

/-! ## Whole numbers at `Float` and at `Rounded` -/

/-- The `Float` of `0`. -/
abbrev floatZero : Float := Float.ofBits 0
/-- The `Float` of `1`. -/
abbrev floatOne : Float := Float.ofBits 0x3FF0000000000000
/-- The `Float` of `-1`. -/
abbrev floatMinusOne : Float := Float.ofBits 0xBFF0000000000000
/-- The `Float` of `2`. -/
abbrev floatTwo : Float := Float.ofBits 0x4000000000000000
/-- The `Float` of `2 ^ (-40)`, the slack and the floor of each witness. -/
abbrev floatSlack : Float := Float.ofBits 0x3D70000000000000

/-- The value of a finite `Float`, from the three fields of its word. -/
theorem value_of_word (number : Float) (mantissa : ℕ) (exponent : ℤ) (negative : Bool)
    (hfinite : FP.IEEE.fp64.exponent number.toBits.toBitVec ≠ 2 ^ FP.IEEE.fp64.exponentBits - 1)
    (hnegative : FP.IEEE.fp64.negative number.toBits.toBitVec = negative)
    (hmantissa : FP.IEEE.fp64.mantissa number.toBits.toBitVec = mantissa)
    (hexponent : FP.IEEE.fp64.scaleExponent number.toBits.toBitVec = exponent) :
    floatValue number = some ((if negative then -1 else 1) * ((mantissa : ℝ) * 2 ^ exponent)) := by
  refine (floatValue_decode number).trans ((FP.IEEE.Interchange.decode?_eq _ _ hfinite).trans ?_)
  rw [← hnegative, ← hmantissa, ← hexponent]
  rfl

/-- A whole number as a rounded number. -/
def whole (number : ℤ) : Rounded := Rounded.mk number

/-- The slack and the floor of each witness, `2 ^ (-40)`. -/
def slack : Rounded := Rounded.mk (2 ^ (-40 : ℤ))

theorem whole_val (number : ℤ) : (whole number).val = number := rfl

theorem zero_eq : LocalExplanations.RoundedRun.zero = whole 0 := by simp [whole]

/-- Rounding does not change a whole number below `2 ^ 53` in size. -/
theorem round_whole {number : ℤ} (hsmall : |number| < 2 ^ 53) : binary64.roundFinite (number : ℝ) = number := by
  refine binary64.roundFinite_exact ⟨number, 0, by decide, by decide, ?_, by simp⟩
  have hreal : |(number : ℝ)| < 2 ^ 53 := by exact_mod_cast hsmall
  exact hreal

theorem whole_add {first second : ℤ} (hsmall : |first + second| < 2 ^ 53) :
    whole first + whole second = whole (first + second) := by
  have hround := round_whole hsmall
  unfold whole
  push_cast at hround ⊢
  exact hround

theorem whole_sub {first second : ℤ} (hsmall : |first - second| < 2 ^ 53) :
    whole first - whole second = whole (first - second) := by
  have hround := round_whole hsmall
  unfold whole
  push_cast at hround ⊢
  exact hround

theorem whole_mul {first second : ℤ} (hsmall : |first * second| < 2 ^ 53) :
    whole first * whole second = whole (first * second) := by
  have hround := round_whole hsmall
  unfold whole
  push_cast at hround ⊢
  exact hround

theorem whole_le {first second : ℤ} : whole first ≤ whole second ↔ first ≤ second := by
  change (first : ℝ) ≤ second ↔ _
  exact_mod_cast Iff.rfl

/-- A whole number of at most `4` is far below the limit of each theorem. -/
theorem whole_le_limit {number : ℤ} (hle : number ≤ 4) : (whole number).val ≤ 2 ^ 1000 := by
  have hreal : (number : ℝ) ≤ 2 ^ 2 := by
    norm_num
    exact_mod_cast hle
  exact hreal.trans (pow_le_pow_right₀ (by norm_num) (by norm_num))

/-- The smallest positive number of binary64 is far below the floor of each witness. -/
theorem minSubnormal_le : binary64.minSubnormal ≤ 2 ^ (-50 : ℤ) := by
  rw [minSubnormal_eq]
  exact zpow_le_zpow_right₀ (by norm_num) (by norm_num)

theorem fixed_whole {number : ℤ} (hsmall : |number| < 2 ^ 53) : Fixed (whole number) := round_whole hsmall

theorem agrees_zero : Agrees floatZero (whole 0) := by
  rw [← zero_eq]
  exact LocalExplanations.RoundedRun.agrees_zero

theorem agrees_one : Agrees floatOne (whole 1) := by
  refine (value_of_word floatOne (2 ^ 52) (-52) false (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel)).trans ?_
  norm_num [whole]

theorem agrees_minusOne : Agrees floatMinusOne (whole (-1)) := by
  refine (value_of_word floatMinusOne (2 ^ 52) (-52) true (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)).trans ?_
  norm_num [whole]

theorem agrees_two : Agrees floatTwo (whole 2) := by
  refine (value_of_word floatTwo (2 ^ 52) (-51) false (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel)).trans ?_
  norm_num [whole]

theorem agrees_slack : Agrees floatSlack slack := by
  refine (value_of_word floatSlack (2 ^ 52) (-92) false (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel)).trans ?_
  norm_num [slack]

theorem agrees_pair {first second : Float} {firstValue secondValue : Rounded} (hfirst : Agrees first firstValue)
    (hsecond : Agrees second secondValue) : ListAgrees [first, second] [firstValue, secondValue] := by
  refine ⟨rfl, fun index hindex => ?_⟩
  match index, hindex with
  | 0, _ => exact hfirst
  | 1, _ => exact hsecond

theorem slack_nonneg : 0 ≤ slack.val := by norm_num [slack]

theorem slack_le : slack.val ≤ 1 := by norm_num [slack]

/-! ## One feature with two bins: K3, K4 and K6

The instance is in the bin with the score `1`, and the other bin has the score `-1`. The offset and the deviations
are zero, so the logit is `1`. -/

/-- The scores of the two bins. -/
def scores : Slice Float := Slice.from [floatOne, floatMinusOne] (by scalar_tac)
/-- The deviations of the two bins. -/
def deviations : Slice Float := Slice.from [floatZero, floatZero] (by scalar_tac)
/-- Both bins are allowed. -/
def allowed : Slice Bool := Slice.from [true, true] (by scalar_tac)
/-- The first bin of the feature, and the end of its bins. -/
def starts : Slice Usize := Slice.from [0#usize, 2#usize] (by scalar_tac)
/-- The bin of the instance. -/
def instanceBins : Slice Usize := Slice.from [0#usize] (by scalar_tac)

/-- The same inputs at `Rounded`. -/
def input (towards : Bool) : Inputs where
  scores := [whole 1, whole (-1)]
  deviations := [whole 0, whole 0]
  allowed := [true, true]
  starts := [0, 2]
  instanceBins := [0]
  featureCount := 1
  sign := whole 1
  deviationWeight := whole 1
  offset := whole 0
  towardsOutcome := towards

theorem bounds : Bounds scores deviations allowed starts instanceBins 1#usize := by
  constructor <;> simp [scores, deviations, allowed, starts, instanceBins]

theorem shape (towards : Bool) : SameShape allowed starts instanceBins 1#usize towards (input towards) := by
  constructor <;> simp [allowed, starts, instanceBins, input]

theorem input_largest (towards : Bool) : (input towards).largest = whole 2 := by
  cases towards <;>
    simp [input, Inputs.largest, Inputs.features, Inputs.sums, Inputs.order, Inputs.base, Inputs.signedOffset,
      featureValues, featureStep, lowestBin, lowestStep, robustScore, EBaMlKernels.ThresholdSearch.widen,
      EBaMlKernels.ThresholdSearch.magnitude, sortByValue, insertByValue, prefixSums, sumStep, List.range',
      List.range_succ, zero_eq, whole_add, whole_sub, whole_mul, whole_le, -Rounded.le_iff]

theorem proper (towards : Bool) : (input towards).Proper where
  sign := Or.inl (by simp [input, whole])
  scores bin := by
    match bin with
    | 0 => exact fixed_whole (by decide)
    | 1 => exact fixed_whole (by decide)
    | _ + 2 => simp [input, Fixed]
  offset := fixed_whole (by decide)
  instance_lt feature hfeature := by
    obtain rfl : feature = 0 := by simpa [input] using hfeature
    simp [input, LocalExplanations.RoundedValues.instanceOf]

theorem valid (towards : Bool) : (input towards).Valid where
  toProper := proper towards
  largest := by
    rw [input_largest]
    exact whole_le_limit (by decide)

theorem valuesMatch (towards : Bool) (floatSlack floatFloor : Float) :
    ValuesMatch ⟨scores.val, deviations.val, floatOne, floatOne, floatZero, floatSlack, floatFloor⟩
      (input towards) where
  inputs_agree :=
    { sign_agrees := agrees_one
      deviationWeight_agrees := agrees_one
      scores_agree := by simpa [scores, input] using agrees_pair agrees_one agrees_minusOne
      deviations_agree := by simpa [deviations, input] using agrees_pair agrees_zero agrees_zero
      sign_unit := (proper towards).sign }
  offset_agrees := agrees_zero
  ranges feature hfeature := by
    obtain rfl : feature = 0 := by simpa [input] using hfeature
    constructor <;> simp [scores, deviations, input, LocalExplanations.RoundedValues.instanceOf]

theorem inputsMatch (towards : Bool) :
    Matches ⟨scores.val, deviations.val, floatOne, floatOne, floatZero, floatSlack, floatSlack⟩ (input towards)
      slack slack where
  toValuesMatch := valuesMatch towards floatSlack floatSlack
  slack_agrees := agrees_slack
  floor_agrees := agrees_slack
  slack_nonneg := slack_nonneg
  slack_le := slack_le
  floor_nonneg := slack_nonneg
  floor_le := slack_le

theorem describes (towards : Bool) : Describes (input towards) 0 where
  deviationWeight_nonneg := by simp [input, whole]
  deviations_nonneg feature bin := by
    fin_cases feature
    fin_cases bin <;> simp [input, whole, entryOf]
  instance_allowed feature := by
    fin_cases feature
    simp [input, LocalExplanations.RoundedValues.instanceOf]
  offset_close := by
    have hunit := errorUnit_nonneg (largest := (input towards).largest.val) (by rw [input_largest]; simp [whole])
    simpa [input, whole] using hunit

theorem sign_eq (towards : Bool) :
    (input towards).sign.val = (model (valid towards) (describes towards)).eps := by
  have hlogit : 0 < (model (valid towards) (describes towards)).logit := by
    have hone : (model (valid towards) (describes towards)).logit = 0 + ∑ _feature : Fin 1, ((1 : ℤ) : ℝ) := by
      refine congrArg (0 + ·) (Finset.sum_congr rfl fun feature _ => ?_)
      fin_cases feature
      rfl
    rw [hone]
    norm_num
  rw [LocalExplanations.Model.eps, ite_eq_left hlogit]
  simp [input, whole]

theorem slack_ge (towards : Bool) : 4 * unitCount (input towards) * binary64.unitRoundoff ≤ slack.val := by
  rw [unitRoundoff_eq]
  norm_num [input, slack]

theorem floor_ge (towards : Bool) : 2 * unitCount (input towards) * binary64.minSubnormal ≤ slack.val := by
  refine (mul_le_mul_of_nonneg_left minSubnormal_le (by simp [input]; norm_num)).trans ?_
  norm_num [input, slack]

/-- The Rust function certifies the answer `1`. -/
theorem certified_answer (towards : Bool) :
    threshold_search scores deviations allowed starts instanceBins 1#usize floatOne floatOne floatZero towards 0#usize
      floatSlack floatSlack ⦃ result =>
        result.certified = true ∧ answerOf ⟨result.found, result.count⟩ = some 1 ⦄ :=
  WP.spec_mono (threshold_search_spec scores deviations allowed starts instanceBins 1#usize floatOne floatOne floatZero
    towards 0#usize floatSlack floatSlack bounds) fun result ⟨_, _, hpassing, _, hcertified⟩ => by
    rw [hpassing, hcertified]
    cases towards <;> decide +kernel

/-- `rust_change` applies to the input: the smallest change that flips the prediction moves one feature. -/
theorem change_witness :
    threshold_search scores deviations allowed starts instanceBins 1#usize floatOne floatOne floatZero false 0#usize
      floatSlack floatSlack ⦃ result => result.certified = true ∧
        (∃ features, (model (valid false) (describes false)).CanFlip features ∧ features.card = 1) ∧
          ∀ features, (model (valid false) (describes false)).CanFlip features → 1 ≤ features.card ⦄ :=
  WP.spec_mono (WP.spec_and (certified_answer false) (rust_change scores deviations allowed starts instanceBins 1#usize
    floatOne floatOne floatZero false 0#usize floatSlack floatSlack bounds (shape false) (valid false)
    (inputsMatch false) (describes false) (sign_eq false) (slack_ge false) (floor_ge false) rfl))
    fun _ ⟨⟨hcertified, hanswer⟩, hchange⟩ => by
    obtain ⟨_, hcount, hadmissible, hflip, hsmallest⟩ := hchange hcertified 1 hanswer
    exact ⟨hcertified, ⟨_, ⟨_, hadmissible, hflip⟩, LocalExplanations.Greedy.card_prefixSet _ hcount⟩, hsmallest⟩

/-- `rust_sufficient` applies to the input: the smallest sufficient reason holds one feature. -/
theorem sufficient_witness :
    threshold_search scores deviations allowed starts instanceBins 1#usize floatOne floatOne floatZero true 0#usize
      floatSlack floatSlack ⦃ result => result.certified = true ∧
        (∃ features, (model (valid true) (describes true)).Sufficient features ∧ features.card = 1) ∧
          ∀ features, (model (valid true) (describes true)).Sufficient features → 1 ≤ features.card ⦄ :=
  WP.spec_mono (WP.spec_and (certified_answer true) (rust_sufficient scores deviations allowed starts instanceBins
    1#usize floatOne floatOne floatZero true 0#usize floatSlack floatSlack bounds (shape true) (valid true)
    (inputsMatch true) (describes true) (sign_eq true) (slack_ge true) (floor_ge true) rfl))
    fun _ ⟨⟨hcertified, hanswer⟩, hreason⟩ => by
    obtain ⟨_, hcount, hsufficient, hsmallest⟩ := hreason hcertified 1 hanswer
    exact ⟨hcertified, ⟨_, hsufficient, LocalExplanations.Greedy.card_prefixSet _ hcount⟩, hsmallest⟩

/-- `rust_gain_table_error` applies to the input. The run is the one of K4 without the order and the sums. -/
theorem gain_table_witness :
    gain_table scores deviations allowed starts instanceBins 1#usize floatOne floatOne floatZero ⦃ result =>
      result.gains.length = 1 ∧ floatValue result.largest = some 2 ⦄ := by
  have hlargest : GainTable.AtRounded.tableLargest (input true) = whole 2 := by
    simp [GainTable.AtRounded.tableLargest, input, Inputs.features, Inputs.base, Inputs.signedOffset, featureValues,
      featureStep, lowestBin, lowestStep, robustScore, EBaMlKernels.ThresholdSearch.widen,
      EBaMlKernels.ThresholdSearch.magnitude, List.range', List.range_succ, zero_eq, whole_add, whole_sub, whole_mul,
      whole_le, -Rounded.le_iff]
  have hshape : GainTable.SameShape allowed starts instanceBins 1#usize (input true) :=
    ⟨(shape true).allowed, (shape true).starts, (shape true).instance_bins, (shape true).feature_count, rfl⟩
  refine WP.spec_mono (GainTable.rust_gain_table_error scores deviations allowed starts instanceBins 1#usize floatOne
    floatOne floatZero (exactOffset := 0) bounds hshape (proper true) (valuesMatch true floatZero floatZero)
    (by rw [hlargest]; exact whole_le_limit (by decide)) (by simp [input, whole])
    (exactLowest (valid true) (describes true) (sign_eq true))) fun result ⟨hvalue, _, hlength, _⟩ => ⟨hlength, ?_⟩
  rw [hvalue, hlargest, whole_val]
  norm_num

/-! ## One margin with two alternatives: K7 and K8

The worst case is `-1`, and each alternative adds `2`. So one pick is enough, and two picks are too many. -/

/-- The worst case of the margin. -/
def worst : Slice Float := Slice.from [floatMinusOne] (by scalar_tac)
/-- The gain of each alternative. -/
def gains : Slice Float := Slice.from [floatTwo, floatTwo] (by scalar_tac)
/-- One pick. -/
def onePick : Slice Usize := Slice.from [0#usize] (by scalar_tac)
/-- Two picks. -/
def twoPicks : Slice Usize := Slice.from [0#usize, 1#usize] (by scalar_tac)

theorem worst_agree : ListAgrees worst.val [whole (-1)] := by
  refine ⟨by simp [worst], fun index hindex => ?_⟩
  obtain rfl : index = 0 := by simpa [worst] using hindex
  simpa [worst] using agrees_minusOne

theorem gains_agree : ListAgrees gains.val [whole 2, whole 2] := by
  simpa [gains] using agrees_pair agrees_two agrees_two

/-- `rust_cover_check_certified` applies to one pick: the kernel certifies that the pick is sufficient, and the exact
sum of the margin is above zero. -/
theorem cover_check_witness :
    cover_check worst gains 1#usize onePick floatSlack floatSlack ⦃ result =>
      result.certified = true ∧ result.sufficient = true ∧
        0 < exactSum [whole (-1)] [whole 2, whole 2] 1 [0] 0 ⦄ := by
  have hfits : CoverCheck.Fits gains 1#usize onePick := by simp [CoverCheck.Fits, gains, onePick]
  have hworst : (1#usize : Usize).val ≤ worst.length := by simp [worst]
  refine WP.spec_mono (WP.spec_and (CoverCheck.cover_check_spec worst gains 1#usize onePick floatSlack floatSlack hfits
    hworst) (rust_cover_check_certified worst gains 1#usize onePick floatSlack floatSlack [whole (-1)]
    [whole 2, whole 2] slack slack hfits hworst worst_agree gains_agree agrees_slack agrees_slack ?_ slack_le ?_
    slack_le ?_)) fun result ⟨⟨_, hsufficient, hcertified, _⟩, hexact⟩ => ?_
  · rw [unitRoundoff_eq]
    norm_num [onePick, slack]
  · refine (mul_le_mul_of_nonneg_left minSubnormal_le (by positivity)).trans ?_
    norm_num [onePick, slack]
  · have hlargest : (coverCheck LocalExplanations.RoundedRun.zero [whole (-1)] [whole 2, whole 2] 1 [0] slack
        slack).largest = whole 1 := by
      simp [coverCheck, totals, totalsStep, marginTotal, addStep, EBaMlKernels.ThresholdSearch.widen,
        EBaMlKernels.ThresholdSearch.magnitude, List.range_succ, zero_eq, whole_add, whole_sub, whole_le,
        -Rounded.le_iff]
    have hpicks : onePick.val.map (·.val) = [0] := by simp [onePick]
    rw [hpicks]
    exact hlargest ▸ whole_le_limit (by decide)
  · have hcertified' : result.certified = true := by
      rw [hcertified]
      decide +kernel
    have hsufficient' : result.sufficient = true := by
      rw [hsufficient]
      decide +kernel
    have hsum := (hexact hcertified').1 hsufficient' 0 (by simp)
    exact ⟨hcertified', hsufficient', by simpa [onePick] using hsum⟩

/-- `rust_prune_cover_minimal` applies to two picks: they pass the test, and the kernel keeps one of them. -/
theorem prune_cover_witness :
    prune_cover worst gains 1#usize twoPicks ⦃ result =>
      result.val.map (·.val) = [0] ∧
        coverSufficient floatZero worst.val gains.val 1 [0] = true ∧
        coverSufficient floatZero worst.val gains.val 1 [] = false ⦄ := by
  have hfits : CoverCheck.Fits gains 1#usize twoPicks := by simp [CoverCheck.Fits, gains, twoPicks]
  have hworst : (1#usize : Usize).val ≤ worst.length := by simp [worst]
  have hpicks : twoPicks.val.map (·.val) = [0, 1] := by simp [twoPicks]
  refine WP.spec_mono (WP.spec_and (CoverPrune.prune_cover_spec worst gains 1#usize twoPicks hfits hworst)
    (rust_prune_cover_minimal worst gains 1#usize twoPicks [whole (-1)] [whole 2, whole 2] hfits hworst worst_agree
    gains_agree ?_ ?_)) fun result ⟨hresult, _, hminimal⟩ => ?_
  · rw [hpicks]
    intro pick hpick margin hmargin
    obtain rfl : margin = 0 := by simpa using hmargin
    rcases (by simpa using hpick : pick = 0 ∨ pick = 1) with rfl | rfl <;> simp [whole]
  · rw [hpicks]
    intro picks hsublist margin hmargin
    obtain rfl : margin = 0 := by simpa using hmargin
    have hcases : picks ∈ List.sublists [0, 1] := List.mem_sublists.mpr hsublist
    rcases (by simpa [List.sublists] using hcases : picks = [] ∨ picks = [0] ∨ picks = [1] ∨ picks = [0, 1])
      with rfl | rfl | rfl | rfl <;>
    · simp only [marginTotal, addStep, EBaMlKernels.ThresholdSearch.widen, EBaMlKernels.ThresholdSearch.magnitude,
        List.foldl, zero_eq]
      simp [whole_add, whole_sub, whole_le, whole_le_limit, -Rounded.le_iff]
  · have hkept : result.val.map (·.val) = [0] := by
      rw [hresult]
      decide +kernel
    rw [hpicks, hkept] at hminimal
    obtain ⟨hpass, hfail⟩ := hminimal (by decide +kernel)
    exact ⟨hkept, hpass, by simpa using hfail 0 (by simp)⟩

end

end EBaMlProofs.Kernels.Witnesses
