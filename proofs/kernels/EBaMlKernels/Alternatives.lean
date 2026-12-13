import EBaMlKernels.ThresholdSearch

/-!
# Kernel K6: the alternatives of a counterfactual

A counterfactual that the covering solvers find is a covering problem (`Covering.lean` and the recourse paper of the
proofs): each margin has a worst case, and each allowed bin of each feature, other than the bin of the instance, is an
alternative with a gain. Kernel K6 computes the numbers of one margin:

1. The anchor of each feature is `sign * score` at the bin of the instance.
2. The gain of an alternative bin is its robust score minus the anchor with `towardsOutcome` (a target class, whose
   robust score is the guaranteed score), and the anchor minus its robust score without (a flip, whose robust score is
   the pessimistic score).
3. The worst case is the base `sign * offset + Σ anchor` with `towardsOutcome`, and `zero - base` without. The sum of
   the anchors is the total of the first steps of K3 (`EBaMlKernels.ThresholdSearch.featureValues` with
   `towardsOutcome = false`), which adds from the first feature to the last.
4. The largest size of a value of the run: the largest size of K3, of `sign * offset`, of the base, and of each
   product `deviationWeight * deviation`, robust score and gain of an alternative.

The definition is generic over the number type. Its instance at `Float` is the arithmetic of the Rust function
`alternative_gains` of `rust/kernels`, and `EBaMlProofs.Kernels.Alternatives.alternative_gains_spec` says that the
Aeneas translation computes `alternativeGains` at `Float`.
-/

namespace EBaMlKernels.Alternatives

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch

variable {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)]

/-- The gains of the alternatives so far, and the largest size of a value. -/
structure Gains (α : Type) where
  gains : List α
  largest : α

/-- The gain of the bin `bin`, appended to the state if the bin is allowed and is not the bin of the instance. -/
def gainStep [Inhabited α] (zero sign deviationWeight : α) (towardsOutcome : Bool) (scores deviations : List α)
    (allowed : List Bool) (instanceBin : Nat) (anchor : α) (state : Gains α) (bin : Nat) : Gains α :=
  if allowed[bin]! then
    if bin ≠ instanceBin then
      let robust := robustScore sign deviationWeight towardsOutcome scores[bin]! deviations[bin]!
      let gain := if towardsOutcome then robust - anchor else anchor - robust
      ⟨state.gains ++ [gain], widen zero (widen zero (widen zero state.largest
          (deviationWeight * deviations[bin]!)) robust) gain⟩
    else state
  else state

/-- The gains of the bins `start` to `stop - 1` of one feature, appended to the state. -/
def binGains [Inhabited α] (zero sign deviationWeight : α) (towardsOutcome : Bool) (scores deviations : List α)
    (allowed : List Bool) (start stop instanceBin : Nat) (anchor : α) (state : Gains α) : Gains α :=
  (List.range' start (stop - start)).foldl
      (gainStep zero sign deviationWeight towardsOutcome scores deviations allowed instanceBin anchor)
    state

/-- The gains of the feature `feature`, appended to the state. -/
def featureGains [Inhabited α] (zero sign deviationWeight : α) (towardsOutcome : Bool) (scores deviations : List α)
    (allowed : List Bool) (starts instanceBins : List Nat) (state : Gains α) (feature : Nat) : Gains α :=
  let instanceBin := starts[feature]! + instanceBins[feature]!
  binGains zero sign deviationWeight towardsOutcome scores deviations allowed starts[feature]! starts[feature + 1]!
      instanceBin
    (sign * scores[instanceBin]!) state

/-- The numbers of one margin of the covering problem of a counterfactual. -/
structure Table (α : Type) where
  worst : α
  gains : List α
  largest : α

/-- Kernel K6: the worst case and the gain of each alternative of one margin, and the largest size of a value. -/
def alternativeGains [Inhabited α] (zero : α) (scores deviations : List α) (allowed : List Bool)
    (starts instanceBins : List Nat) (featureCount : Nat) (sign deviationWeight offset : α)
        (towardsOutcome : Bool) : Table α :=
  let features := featureValues zero sign deviationWeight false scores deviations allowed starts instanceBins
      featureCount
  let signedOffset := sign * offset
  let base := signedOffset + features.total
  let worst := if towardsOutcome then base else zero - base
  let result := (List.range featureCount).foldl
    (featureGains zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins)
    ⟨[], widen zero (widen zero features.largest signedOffset) base⟩
  ⟨worst, result.gains, result.largest⟩

end EBaMlKernels.Alternatives
