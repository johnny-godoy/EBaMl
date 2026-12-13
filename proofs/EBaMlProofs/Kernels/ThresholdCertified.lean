import EBaMlProofs.Kernels.ThresholdSearch
import EBaMlProofs.LocalExplanations.FloatSearch
import EBaMlProofs.LocalExplanations.ThresholdModel
import EBaMlProofs.LocalExplanations.SeveralMargins

/-!
# A certified answer of the Rust kernel of K3 and K4 is the answer of the model

The Rust function `threshold_search` computes `thresholdSearch` at `Float` (`threshold_search_spec`). If its inputs
agree with valid inputs at `Rounded` (`FloatSearch.Matches`), it returns the order, the answer and the flag of the run
at `Rounded` (`FloatSearch.agrees_thresholdSearch`). So when the Rust function certifies its answer, the answer is the
answer of the model that the inputs describe (`ThresholdModel`):

* `rust_change` and `rust_no_change`: K3, the minimum change.
* `rust_sufficient` and `rust_no_sufficient`: K4, the minimum sufficient reason.
* `rust_minimum`: K3 in the form that the choice of the margin (K5, `SeveralMargins.smallest_minimum`) reads.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.ThresholdSearch
open EBaMlProofs.Kernels.FeatureValues EBaMlProofs.Kernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedSearch
open EBaMlProofs.LocalExplanations.RoundedCertified EBaMlProofs.LocalExplanations.FloatSearch
open EBaMlProofs.LocalExplanations.ThresholdModel EBaMlProofs.LocalExplanations.Greedy

namespace EBaMlProofs.Kernels.ThresholdCertified

open ebaml_kernels

variable (scores deviations : Slice Float) (allowed : Slice Bool) (starts instance_bins : Slice Usize)
  (feature_count : Usize) (sign deviationWeight offset : Float) (towards_outcome : Bool) (first : Usize)
      (slack floor : Float)
  {input : Inputs} {roundedSlack roundedFloor : Rounded} {exactOffset : ℝ}

/-- The inputs at `Rounded` have the bins, the flags and the counts of the call. -/
structure SameShape (input : Inputs) : Prop where
  allowed : input.allowed = allowed.val
  starts : input.starts = starts.val.map (·.val)
  instance_bins : input.instanceBins = instance_bins.val.map (·.val)
  feature_count : input.featureCount = feature_count.val
  towards_outcome : input.towardsOutcome = towards_outcome

/-- The Rust function returns the order, the answer and the flag of the run at `Rounded`. -/
theorem rust_follows_rounded
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count)
    (hshape : SameShape allowed starts instance_bins feature_count towards_outcome input) (hvalid : input.Valid)
    (hmatch : Matches ⟨scores.val, deviations.val, sign, deviationWeight, offset, slack,
        floor⟩ input roundedSlack roundedFloor) :
    threshold_search scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
        towards_outcome first
      slack floor ⦃ result =>
        result.order.val.map (·.val) = input.order ∧
          answerOf ⟨result.found, result.count⟩ = firstPassing input.sums.sums input.threshold first.val ∧
          result.certified = clearOfThreshold input.sums.sums input.threshold
            (firstPassing input.sums.sums input.threshold first.val) (tolerance input roundedSlack roundedFloor) ⦄ :=
  WP.spec_mono (threshold_search_spec scores deviations allowed starts instance_bins feature_count sign deviationWeight
      offset
    towards_outcome first slack floor hbounds) fun result ⟨horder, _, hpassing, _, hcertified⟩ => by
    obtain ⟨hrounded_order, -, hrounded_passing, hrounded_certified, -⟩ :=
      agrees_thresholdSearch hvalid hmatch first.val
    simp only [hshape.allowed, hshape.starts, hshape.instance_bins, hshape.feature_count, hshape.towards_outcome]
      at hrounded_order hrounded_passing hrounded_certified
    exact ⟨horder.trans hrounded_order, hpassing.trans hrounded_passing, hcertified.trans hrounded_certified⟩

variable (hbounds : Bounds scores deviations allowed starts instance_bins feature_count)
  (hshape : SameShape allowed starts instance_bins feature_count towards_outcome input) (hvalid : input.Valid)
  (hmatch : Matches ⟨scores.val, deviations.val, sign, deviationWeight, offset, slack,
      floor⟩ input roundedSlack roundedFloor)
  (hdescribes : Describes input exactOffset) (hsign : input.sign.val = (model hvalid hdescribes).eps)
  (hslack : 4 * unitCount input * binary64.unitRoundoff ≤ roundedSlack.val)
  (hfloor : 2 * unitCount input * binary64.minSubnormal ≤ roundedFloor.val)

include hbounds hshape hmatch hsign hslack hfloor

/-- K3: a certified answer `count` of the Rust function is the minimum change of the model. The first `count`
features of the order, moved to the bins that the search chose, flip the prediction, and no change of fewer features
flips it. -/
theorem rust_change (htowards : towards_outcome = false) :
    threshold_search scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
        towards_outcome first
      slack floor ⦃ result => result.certified = true → ∀ count, answerOf ⟨result.found, result.count⟩ = some count →
        result.order.val.map (·.val) = input.order ∧
          ∃ hcount : count ≤ input.featureCount,
            (model hvalid hdescribes).Admissible (prefixSet (order input) hcount)
                (chosenBin hvalid hdescribes hsign) ∧
              (model hvalid hdescribes).robustMargin (prefixSet (order input) hcount)
                (chosenBin hvalid hdescribes hsign) < 0 ∧
              ∀ features, (model hvalid hdescribes).CanFlip features → count ≤ features.card ⦄ :=
  WP.spec_mono (rust_follows_rounded scores deviations allowed starts instance_bins feature_count sign deviationWeight
      offset
    towards_outcome first slack floor hbounds hshape hvalid hmatch)
    fun _ ⟨horder, hpassing, hcertified⟩ hresult _ hcount =>
      ⟨horder, certified_change hvalid hdescribes hsign hslack hfloor (hcertified ▸ hresult)
        (hshape.towards_outcome.trans htowards) (hpassing ▸ hcount)⟩

/-- K3 with no answer: if the Rust function certifies that no answer exists, no change flips the prediction. -/
theorem rust_no_change (htowards : towards_outcome = false) :
    threshold_search scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
        towards_outcome first
      slack floor ⦃ result => result.certified = true → answerOf ⟨result.found, result.count⟩ = none →
        ∀ features, ¬(model hvalid hdescribes).CanFlip features ⦄ :=
  WP.spec_mono (rust_follows_rounded scores deviations allowed starts instance_bins feature_count sign deviationWeight
      offset
    towards_outcome first slack floor hbounds hshape hvalid hmatch)
    fun _ ⟨_, hpassing, hcertified⟩ hresult hnone =>
      certified_no_change hvalid hdescribes hsign hslack hfloor (hcertified ▸ hresult)
        (hshape.towards_outcome.trans htowards) (hpassing ▸ hnone)

/-- K4: a certified answer `count` of the Rust function is the minimum sufficient reason of the model. The first
`count` features of the order are sufficient, and no set of fewer features is sufficient. -/
theorem rust_sufficient (htowards : towards_outcome = true) :
    threshold_search scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
        towards_outcome first
      slack floor ⦃ result => result.certified = true → ∀ count, answerOf ⟨result.found, result.count⟩ = some count →
        result.order.val.map (·.val) = input.order ∧
          ∃ hcount : count ≤ input.featureCount,
            (model hvalid hdescribes).Sufficient (prefixSet (order input) hcount) ∧
              ∀ features, (model hvalid hdescribes).Sufficient features → count ≤ features.card ⦄ :=
  WP.spec_mono (rust_follows_rounded scores deviations allowed starts instance_bins feature_count sign deviationWeight
      offset
    towards_outcome first slack floor hbounds hshape hvalid hmatch)
    fun _ ⟨horder, hpassing, hcertified⟩ hresult _ hcount =>
      ⟨horder, certified_sufficient hvalid hdescribes hsign hslack hfloor (hcertified ▸ hresult)
        (hshape.towards_outcome.trans htowards) (hpassing ▸ hcount)⟩

/-- K4 with no answer: if the Rust function certifies that no answer exists, no set of features is sufficient. -/
theorem rust_no_sufficient (htowards : towards_outcome = true) :
    threshold_search scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
        towards_outcome first
      slack floor ⦃ result => result.certified = true → answerOf ⟨result.found, result.count⟩ = none →
        ∀ features, ¬(model hvalid hdescribes).Sufficient features ⦄ :=
  WP.spec_mono (rust_follows_rounded scores deviations allowed starts instance_bins feature_count sign deviationWeight
      offset
    towards_outcome first slack floor hbounds hshape hvalid hmatch)
    fun _ ⟨_, hpassing, hcertified⟩ hresult hnone =>
      certified_no_sufficient hvalid hdescribes hsign hslack hfloor (hcertified ▸ hresult)
        (hshape.towards_outcome.trans htowards) (hpassing ▸ hnone)

/-- K3 in the form of one margin of K5: a certified answer of the Rust function is the minimum change of the model
(`SeveralMargins.MinimumOf`), so `SeveralMargins.smallest_minimum` applies to the answers of the margins. -/
theorem rust_minimum (htowards : towards_outcome = false) :
    threshold_search scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
        towards_outcome first
      slack floor ⦃ result => result.certified = true →
        EBaMlProofs.LocalExplanations.SeveralMargins.MinimumOf
            (model hvalid hdescribes).CanFlip result.found result.count.val ⦄ :=
  WP.spec_mono (rust_follows_rounded scores deviations allowed starts instance_bins feature_count sign deviationWeight
      offset
    towards_outcome first slack floor hbounds hshape hvalid hmatch)
    fun result ⟨_, hpassing, hcertified⟩ hresult => by
      have hrounded := hcertified ▸ hresult
      have hkernel := hshape.towards_outcome.trans htowards
      refine ⟨fun hfound => ?_, fun hfound features => ?_⟩
      · have hsome : firstPassing input.sums.sums input.threshold first.val = some result.count.val := by
          rw [← hpassing]
          simp [answerOf, hfound]
        obtain ⟨hcount, hadmissible, hflip, hminimal⟩ :=
          certified_change hvalid hdescribes hsign hslack hfloor hrounded hkernel hsome
        exact ⟨⟨_, ⟨_, hadmissible, hflip⟩, (card_prefixSet _ hcount).le⟩, hminimal⟩
      · have hnone : firstPassing input.sums.sums input.threshold first.val = none := by
          rw [← hpassing]
          simp [answerOf, hfound]
        exact certified_no_change hvalid hdescribes hsign hslack hfloor hrounded hkernel hnone features

end EBaMlProofs.Kernels.ThresholdCertified
