import EBaMlKernels.ThresholdSearch

/-!
# Kernel K6: the gain table of one margin

A sufficient reason of a decision with several margins is a covering problem (`Covering.lean` of the proofs): each
margin has a worst case, and each feature has a gain for each margin, which is how much the margin rises when the
feature keeps its value. Kernel K6 computes the numbers of one margin, from the first steps of the threshold search of
K4 (`EBaMlKernels.ThresholdSearch.featureValues` with `towardsOutcome = true`):

1. The gain of each feature is its guaranteed score at the bin of the instance minus its lowest guaranteed score over
   the plausible bins.
2. The worst case of the margin is `sign * offset` plus the sum of the lowest guaranteed scores, which adds from the
   first feature to the last. This is the base of the threshold of K4.
3. The largest size of a value of the run: the largest size of the values of the features, of `sign * offset` and of
   the worst case.

The definition is generic over the number type. Its instance at `Float` is the arithmetic of the Rust function
`gain_table` of `rust/kernels`, and `EBaMlProofs.Kernels.GainTable.gain_table_spec` says that the Aeneas translation
computes `gainTable` at `Float`.
-/

namespace EBaMlKernels.GainTable

open EBaMlKernels.ThresholdSearch

variable {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)]

/-- The numbers of one margin of the covering problem. -/
structure Table (α : Type) where
  worst : α
  gains : List α
  largest : α

/-- Kernel K6: the worst case and the gains of one margin, and the largest size of a value of the run. -/
def gainTable [Inhabited α] (zero : α) (scores deviations : List α) (allowed : List Bool)
    (starts instanceBins : List Nat) (featureCount : Nat) (sign deviationWeight offset : α) : Table α :=
  let features := featureValues zero sign deviationWeight true scores deviations allowed starts instanceBins
      featureCount
  let signedOffset := sign * offset
  let worst := signedOffset + features.total
  ⟨worst, features.values, widen zero (widen zero features.largest signedOffset) worst⟩

end EBaMlKernels.GainTable
