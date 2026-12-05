/-!
# Kernel K1: the groups of neighbouring bins

`EBMGraph.simplify` merges neighbouring bins greedily. The first bin opens a group. Each next bin joins the open group
if it is close to the first bin of the group, and opens a new group otherwise.

`groupStarts` is generic over the closeness test, so the structure theorems of
`EBaMlProofs.GraphSimplification.Greedy` hold for every test. `rowsClose` is generic over the number type: its
instance at `ℝ` is the closeness of the proofs, and its instance at `Float` is the code that runs.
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

/-- The size of a number: `difference` if it is at least `0`, else `-difference`. A NaN is not at least `0`, so its
size is a NaN too. -/
def magnitude {α : Type} [Neg α] [OfNat α 0] [LE α] [DecidableRel (α := α) (· ≤ ·)] (difference : α) : α :=
  if (0 : α) ≤ difference then difference else -difference

/-- A row is close to the anchor if, in every column, the size of `anchor - row` is at most `threshold`. The test of
each column computes one subtraction and one comparison, in this order. A NaN in any column makes the rows not close,
because a comparison with a NaN is false. -/
def rowsClose {α : Type} [Sub α] [Neg α] [OfNat α 0] [LE α] [DecidableRel (α := α) (· ≤ ·)] (threshold : α)
    (anchor row : List α) : Bool :=
  (List.zip anchor row).all fun pair => decide (magnitude (pair.1 - pair.2) ≤ threshold)

instance : OfNat Float 0 := ⟨0.0⟩

/-- The rows of a flat array of `binCount * width` scores, one list of `width` scores for each bin. -/
def rowsOfFlat (flat : FloatArray) (binCount width : Nat) (fits : binCount * width ≤ flat.size) :
    List (List Float) :=
  List.ofFn fun (bin : Fin binCount) => List.ofFn fun (column : Fin width) =>
    flat[bin.val * width + column.val]'(by
      have hbin : bin.val + 1 ≤ binCount := bin.isLt
      have hcolumn : column.val < width := column.isLt
      have hstep : bin.val * width + column.val < (bin.val + 1) * width := by
        rw [Nat.succ_mul]; omega
      have hmono : (bin.val + 1) * width ≤ binCount * width := Nat.mul_le_mul_right width hbin
      omega)

/-- The starts of the groups of a graph of `binCount` bins with `width` scores each, read from `flat` row by row.
Returns an empty array if `flat` holds fewer than `binCount * width` scores. -/
@[export ebaml_group_starts]
def groupStartsFloat (flat : FloatArray) (binCount width : USize) (threshold : Float) : Array USize :=
  if fits : binCount.toNat * width.toNat ≤ flat.size then
    ((groupStarts (rowsClose threshold) (rowsOfFlat flat binCount.toNat width.toNat fits)).map Nat.toUSize).toArray
  else #[]

end EBaMlKernels.GroupStarts
