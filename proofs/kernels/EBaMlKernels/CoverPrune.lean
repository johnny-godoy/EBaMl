import EBaMlKernels.CoverCheck

/-!
# Kernel K8: the removal pass of the greedy of a covering problem

The greedy of a covering problem picks alternatives until the set is sufficient. Its removal pass then tries each pick,
from the last to the first, and removes it when the set without it is still sufficient. Kernel K8 computes:

1. `coverSufficient`: whether every margin is above zero for a list of picks. This is the test `sufficient` of kernel
   K7 (`coverCheck`), with the total of each margin from `marginTotal`.
2. `pruneCover`: the removal pass. It folds the picks from the last to the first, and the kept picks stay in the order
   of the picks.

The definition is generic over the number type. Its instance at `Float` is the arithmetic of the Rust function
`prune_cover` of `rust/kernels`, and `EBaMlProofs.Kernels.CoverPrune.prune_cover_spec` says that the Aeneas translation
computes `pruneCover` at `Float`.
-/

namespace EBaMlKernels.CoverPrune

open EBaMlKernels.ThresholdSearch EBaMlKernels.CoverCheck

variable {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)]

/-- Whether every margin is above zero when the alternatives `choices` are picked. -/
def coverSufficient [Inhabited α] (zero : α) (worst gains : List α) (marginCount : Nat) (choices : List Nat) : Bool :=
  (List.range marginCount).all fun margin =>
    !decide ((marginTotal zero worst gains marginCount choices margin zero).total ≤ zero)

/-- One step of the removal pass: remove `pick` from the kept picks if the set without it is still sufficient. -/
def pruneStep [Inhabited α] (zero : α) (worst gains : List α) (marginCount : Nat) (kept : List Nat) (pick : Nat) :
    List Nat :=
  let without := kept.filter (· != pick)
  if coverSufficient zero worst gains marginCount without then without else kept

/-- Kernel K8: the removal pass, from the last pick to the first. -/
def pruneCover [Inhabited α] (zero : α) (worst gains : List α) (marginCount : Nat) (choices : List Nat) : List Nat :=
  choices.reverse.foldl (pruneStep zero worst gains marginCount) choices

end EBaMlKernels.CoverPrune
