import EBaMlProofs.LocalExplanations.RoundedSearch
import EBaMlProofs.LocalExplanations.ThresholdGap

/-!
# A certified answer of the threshold search on rounded real numbers is exact

Let the search run at `Rounded` on valid inputs, and let `exact` be any values of the features within five units of the
values of the run, and `τ` any threshold within `3 n + 1` units of the threshold of the run. If the tolerance covers
`9 n + 2` units and the run certifies its answer, the answer is the answer of `exact` and `τ`:

* `certified_some`: the first `k` features of the order have an exact sum above `τ`, and every set with an exact sum
  above `τ` has at least `k` features.
* `certified_none`: no set of features has an exact sum above `τ`.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RoundedCertified

open EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedValues
open EBaMlProofs.LocalExplanations.RoundedOrder EBaMlProofs.LocalExplanations.RoundedSearch
open EBaMlProofs.LocalExplanations.Greedy EBaMlProofs.LocalExplanations.ThresholdGap Rounded

variable (input : Inputs)

/-- The order as a permutation of the features. -/
abbrev order : Fin input.featureCount ≃ Fin input.featureCount :=
  RoundedOrder.orderEquiv input.order (sortByValue_perm input.features.values input.featureCount)

/-- The values of the run as a function of the features. -/
abbrev approx (feature : Fin input.featureCount) : ℝ := input.features.values[feature.val]!.val

/-- The terms of the partial sums, in the order. -/
abbrev terms : List Rounded := input.order.map (input.features.values[·]!)

/-- The tolerance of the run. -/
abbrev tolerance (slack floor : Rounded) : Rounded := slack * input.largest + floor

/-- The number of error units that the tolerance must cover. -/
abbrev unitCount : ℝ := 9 * input.featureCount + 2

theorem order_length : input.order.length = input.featureCount := by
  rw [(sortByValue_perm input.features.values input.featureCount).length_eq, List.length_range]

theorem sums_length : input.sums.sums.length = input.featureCount + 1 := by
  have hsums := sums_eq input.features.values input.order ⟨[zero], zero, zero⟩
  rw [show input.sums.sums = _ from hsums]
  simp [order_length]

theorem sums_get {position : Nat} (hposition : position ≤ input.featureCount) :
    input.sums.sums[position]! = partialAt zero (terms input) position := by
  have hsums := sums_eq input.features.values input.order ⟨[zero], zero, zero⟩
  rw [show input.sums.sums = _ from hsums]
  cases position with
  | zero => simp [partialAt]
  | succ position =>
    have hlt : position < input.order.length := by rw [order_length]; omega
    simp [hlt, terms]

theorem partial_le (hvalid : input.Valid) {position : Nat} (hposition : position ≤ input.featureCount) :
    |(partialAt zero (terms input) position).val| ≤ input.largest.val := by
  have hbounds := sums_bounds input.features.values input.order ⟨[zero], zero, zero⟩ (by simp)
    (input.sums_le.trans hvalid.largest)
  exact (hbounds position (by rw [order_length]; exact hposition)).trans input.sums_le

theorem threshold_le (hvalid : input.Valid) : |input.threshold.val| ≤ input.largest.val := by
  obtain ⟨hfixed, hle⟩ := input.base_bounds hvalid
  unfold Inputs.threshold
  split
  · rw [val_sub, val_mk, zero_sub, round_neg, hfixed, abs_neg]
    exact hle
  · exact hle

/-- Each partial sum of the run is within one unit for each term of the exact partial sum of the values of the run. -/
theorem sum_close (hvalid : input.Valid) {position : Nat} (hposition : position ≤ input.featureCount) :
    |(input.sums.sums[position]!).val - partialSum (approx input) (order input) position| ≤ position * input.unit := by
  rw [sums_get input hposition]
  have hlength : ((terms input).take position).length = position := by
    simp [order_length, hposition]
  have herror := sum_error ((terms input).take position) zero (largest := input.largest.val) fun count hcount _ => by
    have hpartial : partialAt zero ((terms input).take position) count = partialAt zero (terms input) count := by
      unfold partialAt
      rw [List.take_take, Nat.min_eq_left (hlength ▸ hcount)]
    rw [hpartial]
    exact partial_le input hvalid (by omega)
  rw [hlength] at herror
  have hsum : ((terms input).take position).map Rounded.val =
      (input.order.take position).map (fun index => (input.features.values[index]!).val) := by
    simp [List.map_take]
    rfl
  rw [hsum, val_mk, zero_add] at herror
  rw [partialSum_orderEquiv input.order _ (fun index => (input.features.values[index]!).val) hposition]
  exact herror

/-- The tolerance covers `9 n + 2` units. -/
theorem tolerance_ge {slack floor : Rounded}
    (hslack : 4 * unitCount input * binary64.unitRoundoff ≤ slack.val)
    (hfloor : 2 * unitCount input * binary64.minSubnormal ≤ floor.val) :
    unitCount input * input.unit ≤ (tolerance input slack floor).val := by
  have hcount : (2 : ℝ) ≤ unitCount input := by
    have hnonneg : (0 : ℝ) ≤ input.featureCount := Nat.cast_nonneg _
    unfold unitCount
    linarith
  simpa using RoundedOrder.tolerance_ge hcount input.largest_nonneg hslack hfloor

variable {input} in
theorem sum_le (hvalid : input.Valid) {position : Nat} (hposition : position ≤ input.featureCount) :
    |(input.sums.sums[position]!).val| ≤ input.largest.val := by
  rw [sums_get input hposition]
  exact partial_le input hvalid hposition

variable {input} {exact : Fin input.featureCount → ℝ} {τ : ℝ} {slack floor : Rounded}

/-- A partial sum that the run tests clear below the threshold is below the exact threshold, with a margin of five
units for each term. -/
theorem below_of_clear (hvalid : input.Valid)
    (hτ : |input.threshold.val - τ| ≤ (3 * input.featureCount + 1) * input.unit)
    (htolerance : unitCount input * input.unit ≤ (tolerance input slack floor).val)
    {position : Nat} (hposition : position ≤ input.featureCount)
    (hclear : (tolerance input slack floor).val <
      RoundedRun.round (input.threshold.val - (input.sums.sums[position]!).val)) :
    partialSum (approx input) (order input) position + position * (5 * input.unit) ≤ τ := by
  have hround := abs_le.1 (round_sub_le (threshold_le input hvalid) (sum_le hvalid hposition))
  have hclose := abs_le.1 (sum_close input hvalid hposition)
  have hτ' := abs_le.1 hτ
  have hunit : 0 ≤ input.unit := errorUnit_nonneg input.largest_nonneg
  have hcount : (position : ℝ) * input.unit ≤ input.featureCount * input.unit :=
    mul_le_mul_of_nonneg_right (by exact_mod_cast hposition) hunit
  unfold unitCount at htolerance
  linarith [hround.1, hround.2, hclose.1, hclose.2, hτ'.1, hτ'.2]

/-- A partial sum that the run tests clear above the threshold is above the exact threshold, with a margin of five
units for each term. -/
theorem above_of_clear (hvalid : input.Valid)
    (hτ : |input.threshold.val - τ| ≤ (3 * input.featureCount + 1) * input.unit)
    (htolerance : unitCount input * input.unit ≤ (tolerance input slack floor).val)
    {position : Nat} (hposition : position ≤ input.featureCount)
    (hclear : (tolerance input slack floor).val <
      RoundedRun.round ((input.sums.sums[position]!).val - input.threshold.val)) :
    τ + position * (5 * input.unit) < partialSum (approx input) (order input) position := by
  have hround := abs_le.1 (round_sub_le (sum_le hvalid hposition) (threshold_le input hvalid))
  have hclose := abs_le.1 (sum_close input hvalid hposition)
  have hτ' := abs_le.1 hτ
  have hunit : 0 ≤ input.unit := errorUnit_nonneg input.largest_nonneg
  have hcount : (position : ℝ) * input.unit ≤ input.featureCount * input.unit :=
    mul_le_mul_of_nonneg_right (by exact_mod_cast hposition) hunit
  unfold unitCount at htolerance
  linarith [hround.1, hround.2, hclose.1, hclose.2, hτ'.1, hτ'.2]

/-- The tests of a certified run hold at each position. -/
theorem clear_of_certified {first : Nat}
    (hcertified : clearOfThreshold input.sums.sums input.threshold (firstPassing input.sums.sums input.threshold first)
      (tolerance input slack floor) = true)
    {position : Nat} (hposition : position ≤ input.featureCount) :
    clearAt input.sums.sums input.threshold (firstPassing input.sums.sums input.threshold first)
      (tolerance input slack floor) position = true :=
  List.all_eq_true.1 hcertified position (List.mem_range.2 (by rw [sums_length]; omega))

/-- A certified answer `k` of the run is the answer of the exact values: the first `k` features of the order have an
exact sum above `τ`, and every set of features with an exact sum above `τ` has at least `k` features. -/
theorem certified_some (hvalid : input.Valid)
    (hexact : ∀ feature, |approx input feature - exact feature| ≤ 5 * input.unit)
    (hτ : |input.threshold.val - τ| ≤ (3 * input.featureCount + 1) * input.unit)
    (hslack : 4 * unitCount input * binary64.unitRoundoff ≤ slack.val)
    (hfloor : 2 * unitCount input * binary64.minSubnormal ≤ floor.val) {first count : Nat}
    (hpassing : firstPassing input.sums.sums input.threshold first = some count)
    (hcertified : clearOfThreshold input.sums.sums input.threshold (firstPassing input.sums.sums input.threshold first)
      (tolerance input slack floor) = true) :
    ∃ hcount : count ≤ input.featureCount,
      τ < ∑ feature ∈ prefixSet (order input) hcount, exact feature ∧
        ∀ features : Finset (Fin input.featureCount), τ < ∑ feature ∈ features, exact feature → count ≤ features.card
  := by
  have htolerance := tolerance_ge input hslack hfloor
  have hcount : count ≤ input.featureCount := by
    have hmem := List.mem_of_find?_eq_some hpassing
    rw [List.mem_range, sums_length] at hmem
    omega
  refine ⟨hcount, gap_threshold_minimal (antitone_orderEquiv input.features.values) hexact hcount ?_ ?_⟩
  · have hclear := clear_of_certified hcertified hcount
    simp only [clearAt, hpassing, lt_irrefl, ↓reduceIte, Bool.not_eq_true', decide_eq_false_iff_not, le_iff,
      val_sub, not_le] at hclear
    exact above_of_clear hvalid hτ htolerance hcount hclear
  · intro position hposition
    have hclear := clear_of_certified hcertified (hposition.le.trans hcount)
    simp only [clearAt, hpassing, hposition, ↓reduceIte, Bool.not_eq_true', decide_eq_false_iff_not, le_iff,
      val_sub, not_le] at hclear
    exact below_of_clear hvalid hτ htolerance (hposition.le.trans hcount) hclear

/-- A certified run with no answer is right: no set of features has an exact sum above `τ`. -/
theorem certified_none (hvalid : input.Valid)
    (hexact : ∀ feature, |approx input feature - exact feature| ≤ 5 * input.unit)
    (hτ : |input.threshold.val - τ| ≤ (3 * input.featureCount + 1) * input.unit)
    (hslack : 4 * unitCount input * binary64.unitRoundoff ≤ slack.val)
    (hfloor : 2 * unitCount input * binary64.minSubnormal ≤ floor.val) {first : Nat}
    (hpassing : firstPassing input.sums.sums input.threshold first = none)
    (hcertified : clearOfThreshold input.sums.sums input.threshold (firstPassing input.sums.sums input.threshold first)
      (tolerance input slack floor) = true)
    (features : Finset (Fin input.featureCount)) : ∑ feature ∈ features, exact feature ≤ τ := by
  have htolerance := tolerance_ge input hslack hfloor
  refine gap_no_answer (antitone_orderEquiv input.features.values) hexact (fun position hposition => ?_) features
  have hclear := clear_of_certified hcertified hposition
  simp only [clearAt, hpassing, Bool.not_eq_true', decide_eq_false_iff_not, le_iff, val_sub, not_le] at hclear
  exact below_of_clear hvalid hτ htolerance hposition hclear

end EBaMlProofs.LocalExplanations.RoundedCertified
