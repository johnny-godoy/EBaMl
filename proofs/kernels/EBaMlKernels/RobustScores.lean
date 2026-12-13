/-!
# Kernel K2: the robust scores

The local explanations move the score of each bin by `deviationWeight` standard deviations, in the direction that makes
a claim
harder to prove. The score of a bin in the direction of the outcome is `sign * score`, where `sign` is `1` for the
positive class and `-1` otherwise. The guaranteed score lowers it to `sign * score - deviationWeight * deviation`, and
the
pessimistic score raises it to `sign * score + deviationWeight * deviation`.

`robustScore` is generic over the number type. Its instance at `ℝ` is the guaranteed score `g` and the pessimistic
score `p` of `EBaMlProofs.LocalExplanations.Model`, and its instance at `Float` is the arithmetic of the code that runs.
The code that runs is the Rust function `robust_scores` of `rust/kernels`.
`EBaMlProofs.Kernels.RobustScores.robust_scores_spec` says that its Aeneas translation computes `robustScores` at
`Float`.

The masks of the bins (plausible, reachable) are Booleans that the caller keeps. The kernel computes a value for every
bin.
-/

namespace EBaMlKernels.RobustScores

/-- The score of one bin moved by `deviationWeight` standard deviations. The order of operations is the order of the
code: the
product `sign * score`, the product `deviationWeight * deviation`, then their difference (`towardsOutcome`) or their
sum. -/
def robustScore {α : Type} [Add α] [Sub α] [Mul α] (sign deviationWeight : α) (towardsOutcome : Bool)
    (score deviation : α) : α :=
  if towardsOutcome then sign * score - deviationWeight * deviation else sign * score + deviationWeight * deviation

/-- The robust score of each bin, in order. -/
def robustScores {α : Type} [Add α] [Sub α] [Mul α] (sign deviationWeight : α) (towardsOutcome : Bool)
    (scores deviations : List α) : List α :=
  List.zipWith (robustScore sign deviationWeight towardsOutcome) scores deviations

end EBaMlKernels.RobustScores
