import EBaMlProofs.LocalExplanations.RoundedErrors
import EBaMlProofs.LocalExplanations.RoundedOrder

/-!
# The errors of the threshold search on rounded real numbers

This file follows `EBaMlKernels.ThresholdSearch.thresholdSearch` at `Rounded`, for inputs that `Valid` describes, and
bounds its errors in units of `errorUnit` of the largest size of the run (`Inputs.unit`):

* `value_error`: each value of a feature is within five units of the exact value with the exact lowest score, and
  within five units of the exact value with the robust score of the bin that the search chose.
* `threshold_error`: the threshold is within `3 n + 2` units of the exact threshold, if the offset is within one unit
  of the exact offset (`offset_close_of_round`).
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RoundedSearch

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedLowest
open EBaMlProofs.LocalExplanations.RoundedValues EBaMlProofs.LocalExplanations.RoundedErrors Rounded

/-- The sums of two functions over a list differ by at most the length times the largest difference. -/
theorem list_sum_sub_le {β : Type} (items : List β) (first second : β → ℝ) {bound : ℝ}
    (hbound : ∀ item ∈ items, |first item - second item| ≤ bound) :
    |(items.map first).sum - (items.map second).sum| ≤ items.length * bound := by
  induction items with
  | nil => simp
  | cons item rest ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_succ]
    have hitem := abs_le.1 (hbound item List.mem_cons_self)
    have hrest := abs_le.1 (ih fun other hother => hbound other (List.mem_cons_of_mem _ hother))
    rw [abs_le]
    constructor <;> linarith [hitem.1, hitem.2, hrest.1, hrest.2]

/-- The inputs of the threshold search at `Rounded`. -/
structure Inputs where
  scores : List Rounded
  deviations : List Rounded
  allowed : List Bool
  starts : List Nat
  instanceBins : List Nat
  featureCount : Nat
  sign : Rounded
  z : Rounded
  offset : Rounded
  towardsOutcome : Bool

namespace Inputs

variable (input : Inputs)

/-- The values of the features. -/
abbrev features : Values Rounded :=
  featureValues zero input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed input.starts
    input.instanceBins input.featureCount

/-- The signed offset `sign * offset`. -/
abbrev signedOffset : Rounded := input.sign * input.offset

/-- The base of the threshold: the signed offset plus the sum of the features. -/
abbrev base : Rounded := input.signedOffset + input.features.total

/-- The threshold of the search. -/
abbrev threshold : Rounded := if input.towardsOutcome then zero - input.base else input.base

/-- The order of the features. -/
abbrev order : List Nat := sortByValue input.features.values input.featureCount

/-- The partial sums of the order. -/
abbrev sums : Sums Rounded := prefixSums zero input.features.values input.order

/-- The largest size of a value of the run. -/
abbrev largest : Rounded :=
  widen zero (widen zero (widen zero input.features.largest input.sums.largest) input.signedOffset) input.base

/-- The error unit of the run. -/
abbrev unit : ℝ := errorUnit input.largest.val

/-- The lowest search of the feature `feature`. -/
abbrev lowest (feature : Nat) : Lowest Rounded :=
  lowestOf input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed input.starts feature

/-- The anchor of the feature `feature`. -/
abbrev anchor (feature : Nat) : Rounded :=
  anchorOf input.sign input.z input.towardsOutcome input.scores input.deviations input.starts input.instanceBins feature

/-- The exact anchor of the feature `feature`: the exact guaranteed score of K4, or the signed score of K3, at the bin
of the instance. -/
def exactAnchor (feature : Nat) : ℝ :=
  let bin := instanceOf input.starts input.instanceBins feature
  if input.towardsOutcome then
    exactRobust input.sign.val input.z.val true input.scores[bin]!.val input.deviations[bin]!.val
  else input.sign.val * input.scores[bin]!.val

/-- The exact robust score of the bin `bin`. -/
def exactAt (bin : Nat) : ℝ :=
  exactRobust input.sign.val input.z.val input.towardsOutcome input.scores[bin]!.val input.deviations[bin]!.val

/-- The exact term of the feature `feature` in the sum of the threshold. -/
def exactSummand (lowestScore : Nat → ℝ) (feature : Nat) : ℝ :=
  if input.towardsOutcome then lowestScore feature else input.exactAnchor feature

/-- The exact threshold for the exact offset `exactOffset`: the margin of K3, or `0 - worst` of K4. The offset of the
inputs is a rounded value near `exactOffset`, for example the rounded difference of an intercept and a threshold. -/
def exactThreshold (exactOffset : ℝ) (lowestScore : Nat → ℝ) : ℝ :=
  let base := input.sign.val * exactOffset +
    ((List.range input.featureCount).map (input.exactSummand lowestScore)).sum
  if input.towardsOutcome then -base else base

/-- The inputs of the search are valid: the sign is `1` or `-1`, the scores and the offset are rounded values, each
bin of the instance is a bin of its feature, and the run does not overflow. -/
structure Valid : Prop where
  sign : input.sign.val = 1 ∨ input.sign.val = -1
  scores : ∀ bin : Nat, Fixed input.scores[bin]!
  offset : Fixed input.offset
  instance_lt : ∀ feature < input.featureCount,
    input.starts[feature]! ≤ instanceOf input.starts input.instanceBins feature ∧
      instanceOf input.starts input.instanceBins feature < input.starts[feature + 1]!
  largest : input.largest.val ≤ 2 ^ 1000

/-- `lowestScore` gives the exact lowest robust score of each feature. -/
def ExactLowest (lowestScore : Nat → ℝ) : Prop :=
  ∀ feature < input.featureCount,
    IsExactLowest input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed
      input.starts[feature]! input.starts[feature + 1]! (lowestScore feature)

/-! ## The bounds of the run -/

theorem features_le : input.features.largest.val ≤ input.largest.val :=
  ((le_widen _ _).trans (le_widen _ _)).trans (le_widen _ _)

theorem features_nonneg : 0 ≤ input.features.largest.val :=
  values_mono input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed input.starts
    input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩

theorem largest_nonneg : 0 ≤ input.largest.val := input.features_nonneg.trans input.features_le

theorem sums_le : input.sums.largest.val ≤ input.largest.val := by
  have hnonneg : 0 ≤ input.sums.largest.val := sums_mono input.features.values input.order ⟨[zero], zero, zero⟩
  exact ((nonneg_le_widen _ hnonneg).trans (le_widen _ _)).trans (le_widen _ _)

theorem signedOffset_val (hvalid : input.Valid) : input.signedOffset.val = input.sign.val * input.offset.val :=
  signed_val hvalid.sign hvalid.offset

theorem signedOffset_le (hvalid : input.Valid) : |input.signedOffset.val| ≤ input.largest.val := by
  have hfixed : Fixed input.signedOffset := by
    unfold Fixed
    rw [input.signedOffset_val hvalid]
    have hoffset := hvalid.offset
    unfold Fixed at hoffset
    rcases hvalid.sign with hsign | hsign <;> rw [hsign]
    · simpa using hoffset
    · simp only [neg_one_mul]
      rw [round_neg, hoffset]
  exact (abs_le_widen hfixed).trans (le_widen _ _)

theorem base_bounds (hvalid : input.Valid) : Fixed input.base ∧ |input.base.val| ≤ input.largest.val :=
  bounded_of_magnitude_le (value := input.signedOffset.val + input.features.total.val)
    (magnitude_le_widen _ input.base) hvalid.largest

/-- The bounds of each feature and of the partial totals. -/
theorem feature_bounds (hvalid : input.Valid) :
    (∀ feature < input.featureCount,
      FeatureBounds input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed input.starts
        input.instanceBins feature input.features.largest.val) ∧
      ∀ count ≤ input.featureCount,
        |(partialAt zero ((List.range input.featureCount).map (summandOf input.sign input.z input.towardsOutcome
          input.scores input.deviations input.allowed input.starts input.instanceBins)) count).val| ≤
          input.features.largest.val := by
  have hbounds := values_bounds input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed
    input.starts input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩ (by simp)
    (input.features_le.trans hvalid.largest)
  refine ⟨fun feature hfeature => hbounds.1 feature (List.mem_range.2 hfeature), fun count hcount => ?_⟩
  exact hbounds.2 count (by simpa using hcount)

theorem values_get {feature : Nat} (hfeature : feature < input.featureCount) :
    input.features.values[feature]! =
      valueOf input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed input.starts
        input.instanceBins feature := by
  have hvalues := (values_eq input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed
    input.starts input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩).1
  rw [show input.features.values = _ from hvalues]
  simp [hfeature]

theorem values_length : input.features.values.length = input.featureCount := by
  have hvalues := (values_eq input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed
    input.starts input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩).1
  rw [show input.features.values = _ from hvalues]
  simp

/-! ## The errors of the values -/

/-- The search for the lowest bin of the feature `feature` chooses an allowed bin of the feature, whose score is within
two units of the exact lowest score and of the exact robust score of the bin. -/
theorem lowest_facts (hvalid : input.Valid) {lowestScore : Nat → ℝ} (hlowest : input.ExactLowest lowestScore)
    {feature : Nat} (hfeature : feature < input.featureCount) :
    let chosen := (input.lowest feature).bin
    input.starts[feature]! ≤ chosen ∧ chosen < input.starts[feature + 1]! ∧ input.allowed[chosen]! = true ∧
      |(input.lowest feature).score.val - lowestScore feature| ≤ 2 * input.unit ∧
      |(input.lowest feature).score.val - input.exactAt chosen| ≤ 2 * input.unit :=
  lowest_error input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed _ _ hvalid.sign
    hvalid.scores (hlowest feature hfeature)
    (((input.feature_bounds hvalid).1 feature hfeature).lowest.trans input.features_le) hvalid.largest

/-- The anchor of each feature is within two units of the exact anchor. -/
theorem anchor_error (hvalid : input.Valid) {feature : Nat} (hfeature : feature < input.featureCount) :
    |(input.anchor feature).val - input.exactAnchor feature| ≤ 2 * input.unit := by
  have hunit : 0 ≤ input.unit := errorUnit_nonneg input.largest_nonneg
  have hbounds := (input.feature_bounds hvalid).1 feature hfeature
  unfold exactAnchor
  by_cases htowards : input.towardsOutcome = true
  · have hstart := hvalid.instance_lt feature hfeature
    have hproducts := lowest_bounds input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed
      (List.range' input.starts[feature]! (input.starts[feature + 1]! - input.starts[feature]!))
      ⟨input.starts[feature]!, zero, false, zero⟩ (hbounds.lowest.trans (input.features_le.trans hvalid.largest))
      _ (List.mem_range'_1.2 ⟨hstart.1, by omega⟩)
    have hproduct := (hproducts.1.2.trans hbounds.lowest).trans input.features_le
    have hanchor := hbounds.anchor_le.trans input.features_le
    simp only [anchorOf, htowards, ↓reduceIte] at hanchor
    simp only [Inputs.anchor, anchorOf, htowards, ↓reduceIte]
    exact robust_error true hvalid.sign (hvalid.scores _) hproduct hanchor
  · simp only [Inputs.anchor, anchorOf, htowards, Bool.false_eq_true, ↓reduceIte]
    rw [signed_val hvalid.sign (hvalid.scores _), sub_self, abs_zero]
    linarith

/-- The value of each feature is within five units of the exact value with the exact lowest score, and of the exact
value with the robust score of the chosen bin. -/
theorem value_error (hvalid : input.Valid) {lowestScore : Nat → ℝ} (hlowest : input.ExactLowest lowestScore)
    {feature : Nat} (hfeature : feature < input.featureCount) :
    |input.features.values[feature]!.val - (input.exactAnchor feature - lowestScore feature)| ≤ 5 * input.unit ∧
      |input.features.values[feature]!.val -
        (input.exactAnchor feature - input.exactAt (input.lowest feature).bin)| ≤ 5 * input.unit := by
  obtain ⟨-, -, -, hlowest_error, hchosen_error⟩ := input.lowest_facts hvalid hlowest hfeature
  have hanchor := input.anchor_error hvalid hfeature
  have hvalue_le := ((input.feature_bounds hvalid).1 feature hfeature).value_le.trans input.features_le
  rw [input.values_get hfeature]
  have hround := round_error_of_le (value := (input.anchor feature).val - (input.lowest feature).score.val) hvalue_le
  change |(input.anchor feature - (input.lowest feature).score).val| ≤ _ at hvalue_le
  simp only [valueOf, val_sub] at hround ⊢
  rw [abs_le] at hround hanchor hlowest_error hchosen_error
  unfold Inputs.unit errorUnit at *
  constructor <;> rw [abs_le] <;> constructor <;>
    linarith [hround.1, hround.2, hanchor.1, hanchor.2, hlowest_error.1, hlowest_error.2, hchosen_error.1,
      hchosen_error.2]

/-! ## The error of the threshold -/

/-- The term of each feature in the sum of the threshold is within two units of its exact term. -/
theorem summand_error (hvalid : input.Valid) {lowestScore : Nat → ℝ} (hlowest : input.ExactLowest lowestScore)
    {feature : Nat} (hfeature : feature < input.featureCount) :
    |(summandOf input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed input.starts
      input.instanceBins feature).val - input.exactSummand lowestScore feature| ≤ 2 * input.unit := by
  unfold exactSummand
  by_cases htowards : input.towardsOutcome = true
  · have hscore := (input.lowest_facts hvalid hlowest hfeature).2.2.2.1
    simp only [Inputs.lowest, htowards] at hscore
    simpa only [summandOf, htowards, ↓reduceIte] using hscore
  · have hanchor := input.anchor_error hvalid hfeature
    simp only [Inputs.anchor, htowards] at hanchor
    simpa only [summandOf, htowards, Bool.false_eq_true, ↓reduceIte] using hanchor

theorem total_eq :
    input.features.total =
      ((List.range input.featureCount).map (summandOf input.sign input.z input.towardsOutcome input.scores
        input.deviations input.allowed input.starts input.instanceBins)).foldl (· + ·) zero :=
  (values_eq input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed input.starts
    input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩).2.2

/-- The offset of the inputs is within one unit of the exact offset that it rounds. -/
theorem offset_close_of_round (hvalid : input.Valid) {exactOffset : ℝ}
    (hround : input.offset.val = RoundedRun.round exactOffset) : |input.offset.val - exactOffset| ≤ input.unit := by
  have hle : |RoundedRun.round exactOffset| ≤ input.largest.val := by
    have hsigned := input.signedOffset_le hvalid
    rw [input.signedOffset_val hvalid, abs_mul, hround] at hsigned
    rcases hvalid.sign with hsign | hsign <;> simpa [hsign] using hsigned
  rw [hround]
  exact round_error_of_le hle

/-- The threshold is within `3 n + 2` units of the exact threshold, if the offset is within one unit of the exact
offset. -/
theorem threshold_error (hvalid : input.Valid) {exactOffset : ℝ} (hoffset : |input.offset.val - exactOffset| ≤ input.unit)
    {lowestScore : Nat → ℝ} (hlowest : input.ExactLowest lowestScore) :
    |input.threshold.val - input.exactThreshold exactOffset lowestScore| ≤ (3 * input.featureCount + 2) * input.unit := by
  set summands := (List.range input.featureCount).map (summandOf input.sign input.z input.towardsOutcome
    input.scores input.deviations input.allowed input.starts input.instanceBins) with hsummands
  have hlength : summands.length = input.featureCount := by simp [hsummands]
  have hpartial := (input.feature_bounds hvalid).2
  have hsum := sum_error summands zero (largest := input.largest.val) fun count hcount _ =>
    (hpartial count (hlength ▸ hcount)).trans input.features_le
  rw [hlength, ← input.total_eq] at hsum
  have hterms := list_sum_sub_le (List.range input.featureCount)
    (fun feature => (summandOf input.sign input.z input.towardsOutcome input.scores input.deviations input.allowed
      input.starts input.instanceBins feature).val) (input.exactSummand lowestScore)
    fun feature hfeature => input.summand_error hvalid hlowest (List.mem_range.1 hfeature)
  rw [List.length_range] at hterms
  rw [hsummands, List.map_map] at hsum
  obtain ⟨hbase_fixed, hbase_le⟩ := input.base_bounds hvalid
  have hround := round_error_of_le (value := input.signedOffset.val + input.features.total.val) hbase_le
  have hbase_val : input.base.val = RoundedRun.round (input.signedOffset.val + input.features.total.val) := rfl
  rw [← hbase_val, input.signedOffset_val hvalid] at hround
  have hthreshold : input.threshold.val = if input.towardsOutcome then -input.base.val else input.base.val := by
    unfold Inputs.threshold
    split
    · rw [val_sub, val_mk, zero_sub, round_neg, hbase_fixed]
    · rfl
  rw [hthreshold]
  unfold exactThreshold
  simp only [Function.comp_def, val_mk, zero_add] at hsum
  have hsigned : |input.sign.val * input.offset.val - input.sign.val * exactOffset| ≤ input.unit := by
    rw [← mul_sub, abs_mul]
    rcases hvalid.sign with hsign | hsign <;> simpa [hsign] using hoffset
  have hgoal : |input.base.val - (input.sign.val * exactOffset +
      ((List.range input.featureCount).map (input.exactSummand lowestScore)).sum)| ≤
      (3 * input.featureCount + 2) * input.unit := by
    rw [abs_le] at hsum hterms hround hsigned ⊢
    unfold Inputs.unit errorUnit at *
    constructor <;> nlinarith [hsum.1, hsum.2, hterms.1, hterms.2, hround.1, hround.2, hsigned.1, hsigned.2]
  split
  · rw [← abs_neg]
    convert hgoal using 2
    ring
  · exact hgoal

end Inputs

end EBaMlProofs.LocalExplanations.RoundedSearch
