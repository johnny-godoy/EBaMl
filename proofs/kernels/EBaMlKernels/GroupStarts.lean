/-!
# Kernel K1: the groups of neighbouring bins

`EBMGraph.simplify` merges neighbouring bins greedily. The first bin opens a group. Each next bin joins the open group
if it is close to the first bin of the group, and opens a new group otherwise.

`groupStarts` is generic over the closeness test, so the structure theorems of
`EBaMlProofs.GraphSimplification.Greedy` hold for every test. `rowsClose` is generic over the number type: its
instance at `ℝ` is the closeness of the proofs, and its instance at `Float` is the test of the code that runs. The code
that runs is the Rust function `group_starts` of `rust/kernels`. `EBaMlProofs.Kernels.GroupStarts.group_starts_spec`
says that its Aeneas translation computes `groupStarts (rowsClose threshold)` at `Float`.
-/

namespace EBaMlKernels.GroupStarts

/-- The starts of the groups after the open group, whose first bin is `anchor`. `index` is the index of the first row
of `rows`. -/
def startsAfter {β : Type} (close : β → β → Bool) (anchor : β) : List β → Nat → List Nat
  | [], _ => []
  | row :: rest, index =>
    if close anchor row then startsAfter close anchor rest (index + 1)
    else index :: startsAfter close row rest (index + 1)

/-- The index of the first bin of each group, in order. The first entry is `0` when `rows` is not empty. -/
def groupStarts {β : Type} (close : β → β → Bool) : List β → List Nat
  | [] => []
  | first :: rest => 0 :: startsAfter close first rest 1

/-- A row is close to the anchor if, in every column, `anchor - row` and `row - anchor` are both at most
`threshold`. The test of each column computes the two subtractions and the two comparisons, in this order. In IEEE
arithmetic `row - anchor` is the negation of `anchor - row`, so the test asks if the size of the difference is at most
`threshold`. A NaN in any column makes the rows not close, because a comparison with a NaN is false. -/
def rowsClose {α : Type} [Sub α] [LE α] [DecidableRel (α := α) (· ≤ ·)] (threshold : α)
    (anchor row : List α) : Bool :=
  (List.zip anchor row).all fun pair => decide (pair.1 - pair.2 ≤ threshold ∧ pair.2 - pair.1 ≤ threshold)

end EBaMlKernels.GroupStarts
