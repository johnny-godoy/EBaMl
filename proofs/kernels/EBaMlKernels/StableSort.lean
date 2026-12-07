/-!
# The stable sort of the kernels K3 and K4

The kernels K3 and K4 sort features by a key, from the largest key to the smallest, and keep the order of features
with equal keys. Python does this with `sorted(..., reverse=True)`, which is stable.

`sortDescending` is that sort, as the merge sort `List.mergeSort` of the Lean core library over the indices. It is
generic over the number type of the keys: its instance at `ℝ` is the sort of the proofs, and its instance at `Float` is
the sort of the code that runs. The code that runs is the Rust function `sort_descending` of `rust/kernels`.
`EBaMlProofs.Kernels.StableSort.sort_descending_eq` says that its Aeneas translation computes `sortDescending` at
`Float` when no key is a NaN.
-/

namespace EBaMlKernels.StableSort

/-- The indices `0` to `count - 1`, from the largest key to the smallest. Indices of equal keys keep their order,
because `List.mergeSort` is stable. -/
def sortDescending {α : Type} [LE α] [DecidableRel (α := α) (· ≤ ·)] (key : Nat → α) (count : Nat) : List Nat :=
  (List.range count).mergeSort fun first second => decide (key second ≤ key first)

end EBaMlKernels.StableSort
