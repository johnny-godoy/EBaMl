import EBaMlKernels.RobustScores

/-!
# Kernels K3 and K4: the threshold search

The minimum change (K3) and the minimum sufficient reason (K4) of a decision with one margin are one search:

1. For each feature, find the first allowed bin with the lowest robust score (`lowestBin`). K3 raises the scores
   (`towardsOutcome = false`) and allows the bins that the counterfactual can reach. K4 lowers them
   (`towardsOutcome = true`) and allows the plausible bins.
2. Compute the value of each feature (`featureValues`): the drop `sign * score - lowest` of K3, or the gain
   `guaranteed - lowest` of K4, where `score` and `guaranteed` are read at the bin of the instance.
3. Sort the features by value, from the largest to the smallest, with the insertion sort of the code: it inserts
   each feature, from the last to the first, before the first feature whose value is at most its own. For values
   with no NaN, this is the stable sort `EBaMlKernels.StableSort.sortDescending`
   (`EBaMlProofs.Kernels.StableSort.insertionSort_keyLE_eq`).
4. Add the values in that order (`prefixSums`), and find the first position, from `first` on, whose sum is above the
   threshold (`firstPassing`). The threshold of K3 is the margin `sign * offset + Σ sign * score`. The threshold of K4
   is `0 - worst`, where the worst case is `sign * offset + Σ lowest`.
5. Check that each tested sum is clear of the threshold by the tolerance `slack * largest + floor`, where `largest` is
   the largest size of a value of the run (`clearOfThreshold`).

Every definition is generic over the number type, and it takes the zero of the type as the argument `zero`. The
comparisons of numbers are `≤` only, as in the code, because the float bridge decides `≤` (`float_le_iff`). Its
instance at `ℝ` is the exact arithmetic. Its instance at `Float` is the arithmetic of the code that runs: the Rust
function `threshold_search` of `rust/kernels`. `EBaMlProofs.Kernels.ThresholdSearch.threshold_search_spec` says that the
Aeneas translation computes `thresholdSearch` at `Float`. The order of operations is the order of the code: each sum
adds from the first term to the last, and the threshold adds `sign * offset` to the sum of the features last.
-/

namespace EBaMlKernels.ThresholdSearch

open EBaMlKernels.RobustScores

variable {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)]

/-- The size of a value: `zero - value` for a negative value, and the value otherwise. -/
def magnitude (zero value : α) : α := if zero ≤ value then value else zero - value

/-- The larger of `largest` and the size of `value`. -/
def widen (zero largest value : α) : α :=
  if magnitude zero value ≤ largest then largest else magnitude zero value

/-- The state of the search for the lowest bin: the bin of the lowest score so far, the score, whether an allowed bin
was seen, and the largest size of a value. -/
structure Lowest (α : Type) where
  bin : Nat
  score : α
  found : Bool
  largest : α

/-- One step of the search for the lowest bin: the bin `bin` replaces the lowest bin if it is allowed and its robust
score is lower, or if it is the first allowed bin. -/
def lowestStep (zero sign deviationWeight : α) (towardsOutcome : Bool) (scores deviations : List α)
    (allowed : List Bool)
    [Inhabited α] (state : Lowest α) (bin : Nat) : Lowest α :=
  let robust := robustScore sign deviationWeight towardsOutcome scores[bin]! deviations[bin]!
  let largest := widen zero (widen zero state.largest (deviationWeight * deviations[bin]!)) robust
  if allowed[bin]! then
    if state.found then
      if state.score ≤ robust then { state with largest } else ⟨bin, robust, true, largest⟩
    else ⟨bin, robust, true, largest⟩
  else { state with largest }

/-- The search for the lowest bin over the bins `start` to `stop - 1`, from the first to the last. -/
def lowestBin [Inhabited α] (zero sign deviationWeight : α) (towardsOutcome : Bool) (scores deviations : List α)
    (allowed : List Bool) (start stop : Nat) : Lowest α :=
  (List.range' start (stop - start)).foldl
      (lowestStep zero sign deviationWeight towardsOutcome scores deviations allowed)
    ⟨start, zero, false, zero⟩

/-- The values of the features so far, their lowest bins counted from the first bin of each feature, the sum that the
threshold adds, and the largest size of a value. -/
structure Values (α : Type) where
  values : List α
  bins : List Nat
  total : α
  largest : α

/-- The value of the feature `feature` and its lowest bin, added to the state. -/
def featureStep [Inhabited α] (zero sign deviationWeight : α) (towardsOutcome : Bool) (scores deviations : List α)
    (allowed : List Bool) (starts instanceBins : List Nat) (state : Values α) (feature : Nat) : Values α :=
  let lowest := lowestBin zero sign deviationWeight towardsOutcome scores deviations allowed starts[feature]!
      starts[feature + 1]!
  let instanceBin := starts[feature]! + instanceBins[feature]!
  let anchor := if towardsOutcome then robustScore sign deviationWeight true scores[instanceBin]!
      deviations[instanceBin]!
    else sign * scores[instanceBin]!
  let value := anchor - lowest.score
  let summand := if towardsOutcome then lowest.score else anchor
  let largest := widen zero (widen zero (widen zero (widen zero state.largest lowest.largest) anchor) value)
    (state.total + summand)
  ⟨state.values ++ [value], state.bins ++ [lowest.bin - starts[feature]!], state.total + summand, largest⟩

/-- The values of the first `featureCount` features, in order. -/
def featureValues [Inhabited α] (zero sign deviationWeight : α) (towardsOutcome : Bool) (scores deviations : List α)
    (allowed : List Bool) (starts instanceBins : List Nat) (featureCount : Nat) : Values α :=
  (List.range featureCount).foldl
      (featureStep zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins)
    ⟨[], [], zero, zero⟩

/-- `index` inserted before the first index of `sorted` whose value is at most the value of `index`, or at the end. -/
def insertByValue [Inhabited α] (values : List α) (index : Nat) :
    List Nat → List Nat
  | [] => [index]
  | other :: rest =>
    if values[other]! ≤ values[index]! then index :: other :: rest else other :: insertByValue values index rest

/-- The indices `0` to `count - 1`, from the largest value to the smallest: each index, from the last to the first, is
inserted with `insertByValue`. -/
def sortByValue [Inhabited α] (values : List α) (count : Nat) : List Nat :=
  (List.range count).foldr (insertByValue values) []

/-- The partial sums so far, the last sum, and the largest size of a sum. -/
structure Sums (α : Type) where
  sums : List α
  sum : α
  largest : α

/-- The value of the feature `index` added to the sum. -/
def sumStep [Inhabited α] (zero : α) (values : List α) (state : Sums α) (index : Nat) : Sums α :=
  ⟨state.sums ++ [state.sum + values[index]!], state.sum + values[index]!,
    widen zero state.largest (state.sum + values[index]!)⟩

/-- The sum of the first `j` values of the order, for `j` from `0` to the length of the order. -/
def prefixSums [Inhabited α] (zero : α) (values : List α) (order : List Nat) : Sums α :=
  order.foldl (sumStep zero values) ⟨[zero], zero, zero⟩

/-- The first position `j` at least `first` whose sum is above the threshold. -/
def firstPassing [Inhabited α] (sums : List α) (threshold : α) (first : Nat) : Option Nat :=
  (List.range sums.length).find? fun position => decide (first ≤ position) && !decide (sums[position]! ≤ threshold)

/-- The test of the sum at `position`: before the answer, or with no answer, the sum is more than `tolerance` below
the threshold; at the answer, it is more than `tolerance` above it. -/
def clearAt [Inhabited α] (sums : List α) (threshold : α) (passing : Option Nat) (tolerance : α) (position : Nat) :
    Bool :=
  match passing with
  | none => !decide (threshold - sums[position]! ≤ tolerance)
  | some count =>
    if position < count then !decide (threshold - sums[position]! ≤ tolerance)
    else if position = count then !decide (sums[position]! - threshold ≤ tolerance)
    else true

/-- Every tested sum is clear of the threshold by the tolerance. -/
def clearOfThreshold [Inhabited α] (sums : List α) (threshold : α) (passing : Option Nat) (tolerance : α) : Bool :=
  (List.range sums.length).all (clearAt sums threshold passing tolerance)

/-- The answer of the search. -/
structure Answer (α : Type) where
  order : List Nat
  bins : List Nat
  passing : Option Nat
  total : α
  certified : Bool

/-- Kernels K3 and K4: the threshold search. -/
def thresholdSearch [Inhabited α] (zero : α) (scores deviations : List α)
    (allowed : List Bool) (starts instanceBins : List Nat) (featureCount : Nat) (sign deviationWeight offset : α)
    (towardsOutcome : Bool) (first : Nat) (slack floor : α) : Answer α :=
  let features := featureValues zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
      featureCount
  let base := sign * offset + features.total
  let threshold := if towardsOutcome then zero - base else base
  let order := sortByValue features.values featureCount
  let sums := prefixSums zero features.values order
  let largest := widen zero (widen zero (widen zero features.largest sums.largest) (sign * offset)) base
  let passing := firstPassing sums.sums threshold first
  let tolerance := slack * largest + floor
  ⟨order, features.bins, passing, base + sums.sums[passing.getD 0]!,
    clearOfThreshold sums.sums threshold passing tolerance⟩

end EBaMlKernels.ThresholdSearch
