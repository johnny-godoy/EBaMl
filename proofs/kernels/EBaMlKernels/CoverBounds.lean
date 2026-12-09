/-!
# Kernel K10: the status of a cover and the bound of the cost

Kernel K10 computes two results of a search of a covering problem:

1. `coverStatus`: the status of the set that the search returns. `0`: a search by size found a set whose size is at
   most its lower bound. `1`: the solver proved the set. `2`: no proof. `3`: kernel K7 did not certify the check of the
   set, which overrides the other cases.
2. `costBound`: a number of changes that every plan needs, times the cheapest cost of a change.

The definitions are generic over the number type. Their instances at `Float` are the Rust functions `cover_status` and
`cost_bound` of `rust/kernels`, and `EBaMlProofs.Kernels.CoverBounds` says that the Aeneas translation computes them.
-/

namespace EBaMlKernels.CoverBounds

/-- The status of a cover, as a code. -/
def coverStatus (size lowerBound : Nat) (bySize proved certified : Bool) : Nat :=
  if !certified then 3 else if bySize && decide (size ≤ lowerBound) then 0 else if proved then 1 else 2

/-- The bound of the cost of every plan. -/
def costBound {α : Type} [Mul α] (count cheapest : α) : α := count * cheapest

end EBaMlKernels.CoverBounds
