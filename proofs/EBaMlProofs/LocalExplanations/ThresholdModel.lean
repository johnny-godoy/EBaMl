import EBaMlProofs.LocalExplanations.RoundedCertified
import EBaMlProofs.LocalExplanations.Model

/-!
# A certified answer of the threshold search is the answer of the model

The inputs of the search describe a binary EBM without interactions (`Inputs.model`): the bins of the feature `i` are
`Fin (width i)`, the bin `v` reads the entry `starts[i] + v` of the lists, and the plausible bins are the allowed
bins. If the sign of the search is the sign `ε` of the model, the exact values of the search are the drops (K3) or the
gains (K4) of the model, and its exact threshold is the margin (K3) or `-W(∅)` (K4). So a certified answer of the run
at `Rounded` is the answer of the model:

* `certified_change` and `certified_no_change` (K3): the first `k` features of the order, moved to the bins that the
  search chose, flip the prediction, and no change of fewer features flips it; or no change flips it.
* `certified_sufficient` and `certified_no_sufficient` (K4): the first `k` features of the order are sufficient, and
  no smaller set is; or no set is.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.ThresholdModel

open EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedValues
open EBaMlProofs.LocalExplanations.RoundedErrors EBaMlProofs.LocalExplanations.RoundedSearch
open EBaMlProofs.LocalExplanations.RoundedCertified EBaMlProofs.LocalExplanations.Greedy Rounded

variable (input : Inputs)

/-- The number of bins of the feature `feature`. -/
abbrev width (feature : Fin input.featureCount) : Nat := input.starts[feature.val + 1]! - input.starts[feature.val]!

/-- The entry of the lists for the bin `bin` of the feature `feature`. -/
abbrev entryOf (feature : Fin input.featureCount) (bin : Fin (width input feature)) : Nat :=
  input.starts[feature.val]! + bin.val

/-- The allowed bins of the feature `feature`. -/
def allowedBins (feature : Fin input.featureCount) : Finset (Fin (width input feature)) :=
  Finset.univ.filter fun bin => input.allowed[entryOf input feature bin]! = true

/-- The inputs describe a model with the exact offset `exactOffset`: `deviationWeight` and each deviation are not
negative, the bin
of each instance is allowed, and the offset of the inputs is within one unit of `exactOffset`
(`RoundedSearch.Inputs.offset_close_of_round` gives this for a rounded offset). -/
structure Describes (exactOffset : ℝ) : Prop where
  deviationWeight_nonneg : 0 ≤ input.deviationWeight.val
  deviations_nonneg : ∀ feature bin, 0 ≤ input.deviations[entryOf input feature bin]!.val
  instance_allowed : ∀ feature : Fin input.featureCount,
    input.allowed[instanceOf input.starts input.instanceBins feature.val]! = true
  offset_close : |input.offset.val - exactOffset| ≤ input.unit

variable {input} {exactOffset : ℝ}

theorem instance_lt_width (hvalid : input.Valid) (feature : Fin input.featureCount) :
    input.instanceBins[feature.val]! < width input feature := by
  have := hvalid.instance_lt feature.val feature.2
  unfold instanceOf at this
  change input.instanceBins[feature.val]! < input.starts[feature.val + 1]! - input.starts[feature.val]!
  omega

theorem starts_le (hvalid : input.Valid) (feature : Fin input.featureCount) :
    input.starts[feature.val]! ≤ input.starts[feature.val + 1]! := by
  have := hvalid.instance_lt feature.val feature.2
  omega

/-- The model that the inputs describe. -/
def model (hvalid : input.Valid) (hdescribes : Describes input exactOffset) :
    Model (Fin input.featureCount) (fun feature => Fin (width input feature)) where
  b := exactOffset
  deviationWeight := input.deviationWeight.val
  s feature bin := input.scores[entryOf input feature bin]!.val
  sd feature bin := input.deviations[entryOf input feature bin]!.val
  P := allowedBins input
  c feature := ⟨input.instanceBins[feature.val]!, instance_lt_width hvalid feature⟩
  deviationWeight_nonneg := hdescribes.deviationWeight_nonneg
  sd_nonneg := hdescribes.deviations_nonneg
  c_mem feature := by
    simp only [allowedBins, Finset.mem_filter, Finset.mem_univ, true_and]
    exact hdescribes.instance_allowed feature

variable (hvalid : input.Valid) (hdescribes : Describes input exactOffset)

/-- The score that the search minimizes: the guaranteed score `g` of K4, or the pessimistic score `p` of K3. -/
def robustOf (feature : Fin input.featureCount) (bin : Fin (width input feature)) : ℝ :=
  if input.towardsOutcome then (model hvalid hdescribes).g feature bin else (model hvalid hdescribes).p feature bin

theorem robustOf_eq :
    robustOf hvalid hdescribes =
      if input.towardsOutcome then (model hvalid hdescribes).g else (model hvalid hdescribes).p := by
  funext feature bin
  unfold robustOf
  split <;> rfl

theorem exactAt_entry (hsign : input.sign.val = (model hvalid hdescribes).eps) (feature : Fin input.featureCount)
    (bin : Fin (width input feature)) :
    input.exactAt (entryOf input feature bin) = robustOf hvalid hdescribes feature bin := by
  unfold Inputs.exactAt exactRobust robustOf Model.g Model.p Model.t
  rw [hsign]
  rfl

/-- The exact lowest score of each feature, as a function of the index of the feature. -/
def lowestScore (index : Nat) : ℝ :=
  if hindex : index < input.featureCount then
    (model hvalid hdescribes).pmin (robustOf hvalid hdescribes) ⟨index, hindex⟩
  else 0

theorem exactLowest (hsign : input.sign.val = (model hvalid hdescribes).eps) :
    input.ExactLowest (lowestScore hvalid hdescribes) := by
  intro index hindex
  obtain ⟨feature, rfl⟩ : ∃ feature : Fin input.featureCount, feature.val = index := ⟨⟨index, hindex⟩, rfl⟩
  have hstarts := starts_le hvalid feature
  have hlowest : lowestScore hvalid hdescribes feature.val =
      (model hvalid hdescribes).pmin (robustOf hvalid hdescribes) feature := by
    simp [lowestScore, feature.2]
  constructor
  · obtain ⟨bin, hbin, hmin⟩ := Finset.exists_mem_eq_inf' (s := (model hvalid hdescribes).P feature)
      ⟨_, (model hvalid hdescribes).c_mem feature⟩ (robustOf hvalid hdescribes feature)
    have hallowed : input.allowed[entryOf input feature bin]! = true := by
      simpa [model, allowedBins] using hbin
    have hbin_lt : bin.val < input.starts[feature.val + 1]! - input.starts[feature.val]! := bin.2
    refine ⟨entryOf input feature bin, Nat.le_add_right _ _, by simp only [entryOf]; omega, hallowed, ?_⟩
    rw [hlowest, Model.pmin, hmin]
    exact (exactAt_entry hvalid hdescribes hsign feature bin).symm
  · intro entry hstart hstop hallowed
    have hwidth : entry - input.starts[feature.val]! < width input feature := by
      change _ < input.starts[feature.val + 1]! - input.starts[feature.val]!
      omega
    have hentry : entryOf input feature ⟨entry - input.starts[feature.val]!, hwidth⟩ = entry := by
      simp only [entryOf]
      omega
    have hmem : (⟨entry - input.starts[feature.val]!, hwidth⟩ : Fin (width input feature)) ∈
        (model hvalid hdescribes).P feature := by
      simp only [model, allowedBins, Finset.mem_filter, Finset.mem_univ, true_and, hentry]
      exact hallowed
    rw [hlowest]
    have hle := (model hvalid hdescribes).pmin_le (robustOf hvalid hdescribes) hmem
    rw [← exactAt_entry hvalid hdescribes hsign feature, hentry] at hle
    exact hle

theorem exactAnchor_eq (hsign : input.sign.val = (model hvalid hdescribes).eps) (feature : Fin input.featureCount) :
    input.exactAnchor feature.val =
      if input.towardsOutcome then (model hvalid hdescribes).g feature ((model hvalid hdescribes).c feature)
      else (model hvalid hdescribes).t feature ((model hvalid hdescribes).c feature) := by
  unfold Inputs.exactAnchor exactRobust Model.g Model.t
  rw [hsign]
  by_cases htowards : input.towardsOutcome = true <;> simp [htowards, model, instanceOf, entryOf]

/-- The exact value of each feature is its drop (K3) or its gain (K4). -/
theorem exact_value_eq (hsign : input.sign.val = (model hvalid hdescribes).eps) (feature : Fin input.featureCount) :
    input.exactAnchor feature.val - lowestScore hvalid hdescribes feature.val =
      if input.towardsOutcome then (model hvalid hdescribes).gain feature
      else (model hvalid hdescribes).drop feature := by
  rw [exactAnchor_eq hvalid hdescribes hsign]
  simp only [lowestScore, feature.2, ↓reduceDIte, Fin.eta, robustOf_eq]
  by_cases htowards : input.towardsOutcome = true <;>
    simp [htowards, Model.gain, Model.drop]

theorem list_sum_eq (summand : Nat → ℝ) :
    ((List.range input.featureCount).map summand).sum = ∑ feature : Fin input.featureCount, summand feature.val := by
  rw [Fin.sum_univ_eq_sum_range, ← List.toFinset_range, List.sum_toFinset _ List.nodup_range]

/-- The exact threshold is the margin (K3) or `-W(∅)` (K4). -/
theorem exact_threshold_eq (hsign : input.sign.val = (model hvalid hdescribes).eps) :
    input.exactThreshold exactOffset (lowestScore hvalid hdescribes) =
      if input.towardsOutcome then -(model hvalid hdescribes).worst ∅ else (model hvalid hdescribes).margin := by
  unfold Inputs.exactThreshold
  rw [list_sum_eq]
  have hsummand : ∀ feature : Fin input.featureCount,
      input.exactSummand (lowestScore hvalid hdescribes) feature.val =
        if input.towardsOutcome then (model hvalid hdescribes).pmin (model hvalid hdescribes).g feature
        else (model hvalid hdescribes).t feature ((model hvalid hdescribes).c feature) := by
    intro feature
    unfold Inputs.exactSummand
    rw [exactAnchor_eq hvalid hdescribes hsign]
    by_cases htowards : input.towardsOutcome = true <;> simp [htowards, lowestScore, feature.2, robustOf_eq]
  simp only [hsummand, hsign]
  by_cases htowards : input.towardsOutcome = true <;>
    simp [htowards, Model.worst, Model.margin, model]

/-! ## The corollaries -/

variable (hsign : input.sign.val = (model hvalid hdescribes).eps)

/-- The exact value of the model that the search approximates: the gain (K4) or the drop (K3). -/
abbrev modelValue (feature : Fin input.featureCount) : ℝ :=
  if input.towardsOutcome then (model hvalid hdescribes).gain feature else (model hvalid hdescribes).drop feature

/-- The exact threshold of the model: `-W(∅)` (K4) or the margin (K3). -/
abbrev modelThreshold : ℝ :=
  if input.towardsOutcome then -(model hvalid hdescribes).worst ∅ else (model hvalid hdescribes).margin

include hsign in
theorem values_close (feature : Fin input.featureCount) :
    |approx input feature - modelValue hvalid hdescribes feature| ≤ 5 * input.unit := by
  have herror := (input.value_error hvalid.toProper (input.covers_largest hvalid)
      (exactLowest hvalid hdescribes hsign) feature.2).1
  rw [exact_value_eq hvalid hdescribes hsign] at herror
  exact herror

include hsign in
theorem threshold_close :
    |input.threshold.val - modelThreshold hvalid hdescribes| ≤ (3 * input.featureCount + 2) * input.unit := by
  have herror := input.threshold_error hvalid.toProper (input.covers_largest hvalid) hdescribes.offset_close
      (exactLowest hvalid hdescribes hsign)
  rw [exact_threshold_eq hvalid hdescribes hsign] at herror
  exact herror

/-- The bin that the search chose for the feature `feature`. -/
def chosenBin (feature : Fin input.featureCount) : Fin (width input feature) :=
  ⟨(input.lowest feature.val).bin - input.starts[feature.val]!, by
    obtain ⟨hstart, hstop, -⟩ := input.lowest_facts hvalid.toProper (input.covers_largest hvalid)
        (exactLowest hvalid hdescribes hsign) feature.2
    change _ < input.starts[feature.val + 1]! - input.starts[feature.val]!
    omega⟩

theorem entryOf_chosenBin (feature : Fin input.featureCount) :
    entryOf input feature (chosenBin hvalid hdescribes hsign feature) = (input.lowest feature.val).bin := by
  obtain ⟨hstart, -, -⟩ := input.lowest_facts hvalid.toProper (input.covers_largest hvalid)
      (exactLowest hvalid hdescribes hsign) feature.2
  simp only [entryOf, chosenBin]
  omega

theorem chosenBin_mem (feature : Fin input.featureCount) :
    chosenBin hvalid hdescribes hsign feature ∈ (model hvalid hdescribes).P feature := by
  obtain ⟨-, -, hallowed, -⟩ := input.lowest_facts hvalid.toProper (input.covers_largest hvalid)
      (exactLowest hvalid hdescribes hsign) feature.2
  simp only [model, allowedBins, Finset.mem_filter, Finset.mem_univ, true_and, entryOf_chosenBin]
  exact hallowed

variable {slack floor : Rounded} (hslack : 4 * unitCount input * binary64.unitRoundoff ≤ slack.val)
  (hfloor : 2 * unitCount input * binary64.minSubnormal ≤ floor.val) {first : Nat}
  (hcertified : clearOfThreshold input.sums.sums input.threshold (firstPassing input.sums.sums input.threshold first)
    (tolerance input slack floor) = true)

include hsign hslack hfloor hcertified

/-- K3, the minimum change. If the run certifies the answer `count`, the first `count` features of the order, moved to
the bins that the search chose, flip the prediction, and no change of fewer features flips it. -/
theorem certified_change (htowards : input.towardsOutcome = false) {count : Nat}
    (hpassing : firstPassing input.sums.sums input.threshold first = some count) :
    ∃ hcount : count ≤ input.featureCount,
      (model hvalid hdescribes).Admissible (prefixSet (order input) hcount) (chosenBin hvalid hdescribes hsign) ∧
        (model hvalid hdescribes).robustMargin (prefixSet (order input) hcount)
          (chosenBin hvalid hdescribes hsign) < 0 ∧
        ∀ features, (model hvalid hdescribes).CanFlip features → count ≤ features.card := by
  have hτ := threshold_close hvalid hdescribes hsign
  simp only [modelThreshold, htowards, Bool.false_eq_true, ↓reduceIte] at hτ
  have hexact := values_close hvalid hdescribes hsign
  simp only [modelValue, htowards, Bool.false_eq_true, ↓reduceIte] at hexact
  have hchosen : ∀ feature : Fin input.featureCount,
      |approx input feature - ((model hvalid hdescribes).t feature ((model hvalid hdescribes).c feature) -
        (model hvalid hdescribes).p feature (chosenBin hvalid hdescribes hsign feature))| ≤ 5 * input.unit := by
    intro feature
    have herror := (input.value_error hvalid.toProper (input.covers_largest hvalid)
        (exactLowest hvalid hdescribes hsign) feature.2).2
    rw [exactAnchor_eq hvalid hdescribes hsign, ← entryOf_chosenBin hvalid hdescribes hsign,
      exactAt_entry hvalid hdescribes hsign, robustOf_eq] at herror
    simp only [htowards, Bool.false_eq_true, ↓reduceIte] at herror
    exact herror
  obtain ⟨hcount, hflip, -⟩ := certified_some hvalid hchosen hτ hslack hfloor hpassing hcertified
  obtain ⟨-, -, hminimal⟩ := certified_some hvalid hexact hτ hslack hfloor hpassing hcertified
  refine ⟨hcount, fun feature _ => chosenBin_mem hvalid hdescribes hsign feature, ?_, fun features hflips => ?_⟩
  · rw [Model.robustMargin_eq]
    linarith
  · exact hminimal features (((model hvalid hdescribes).canFlip_iff features).1 hflips)

/-- K3 with no answer: if the run certifies that no answer exists, no change flips the prediction. -/
theorem certified_no_change (htowards : input.towardsOutcome = false)
    (hpassing : firstPassing input.sums.sums input.threshold first = none) (features : Finset
        (Fin input.featureCount)) :
    ¬(model hvalid hdescribes).CanFlip features := by
  have hτ := threshold_close hvalid hdescribes hsign
  simp only [modelThreshold, htowards, Bool.false_eq_true, ↓reduceIte] at hτ
  have hexact := values_close hvalid hdescribes hsign
  simp only [modelValue, htowards, Bool.false_eq_true, ↓reduceIte] at hexact
  rw [Model.canFlip_iff, not_lt]
  exact certified_none hvalid hexact hτ hslack hfloor hpassing hcertified features

/-- K4, the minimum sufficient reason. If the run certifies the answer `count`, the first `count` features of the order
are sufficient, and no set of fewer features is sufficient. -/
theorem certified_sufficient (htowards : input.towardsOutcome = true) {count : Nat}
    (hpassing : firstPassing input.sums.sums input.threshold first = some count) :
    ∃ hcount : count ≤ input.featureCount,
      (model hvalid hdescribes).Sufficient (prefixSet (order input) hcount) ∧
        ∀ features, (model hvalid hdescribes).Sufficient features → count ≤ features.card := by
  have hτ := threshold_close hvalid hdescribes hsign
  simp only [modelThreshold, htowards, ↓reduceIte] at hτ
  have hexact := values_close hvalid hdescribes hsign
  simp only [modelValue, htowards, ↓reduceIte] at hexact
  obtain ⟨hcount, hpasses, hminimal⟩ := certified_some hvalid hexact hτ hslack hfloor hpassing hcertified
  exact ⟨hcount, ((model hvalid hdescribes).sufficient_iff _).2 hpasses, fun features hsufficient =>
    hminimal features (((model hvalid hdescribes).sufficient_iff features).1 hsufficient)⟩

/-- K4 with no answer: if the run certifies that no answer exists, no set of features is sufficient. -/
theorem certified_no_sufficient (htowards : input.towardsOutcome = true)
    (hpassing : firstPassing input.sums.sums input.threshold first = none) (features : Finset
        (Fin input.featureCount)) :
    ¬(model hvalid hdescribes).Sufficient features := by
  have hτ := threshold_close hvalid hdescribes hsign
  simp only [modelThreshold, htowards, ↓reduceIte] at hτ
  have hexact := values_close hvalid hdescribes hsign
  simp only [modelValue, htowards, ↓reduceIte] at hexact
  rw [Model.sufficient_iff, not_lt]
  exact certified_none hvalid hexact hτ hslack hfloor hpassing hcertified features

end EBaMlProofs.LocalExplanations.ThresholdModel
