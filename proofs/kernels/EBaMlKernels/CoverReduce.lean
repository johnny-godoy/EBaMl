/-!
# Kernel K9: the reduction of a covering problem

A covering problem has groups of alternatives, and each alternative has one gain for each margin
(`Recourse/Reduction.lean`). The reduction removes the alternatives that no smallest set needs. Kernel K9 computes:

1. `rowUseful`: whether the row of an alternative has a gain above zero for some margin. The test is "not at most
   zero", because the float bridge of the proofs decides `≤`.
2. `rowDominates`: whether one row has a gain at least as large as another row for every margin, and a larger gain for
   some margin or a lower row.
3. `rowKept`: whether a row is useful and no useful row of its group dominates it.
4. `reduceCover`: the kept rows of each group, group after group. The group `group` holds the rows from
   `bounds[group]` to `bounds[group + 1]`.

The gain of the row `row` for the margin `margin` is `gains[row * marginCount + margin]`. The definition is generic
over the number type. Its instance at `Float` is the arithmetic of the Rust function `reduce_cover` of `rust/kernels`,
and `EBaMlProofs.Kernels.CoverReduce.reduce_cover_spec` says that the Aeneas translation computes `reduceCover` at
`Float`.
-/

namespace EBaMlKernels.CoverReduce

variable {α : Type} [LE α] [DecidableRel (α := α) (· ≤ ·)] [Inhabited α]

/-- The gain of the row `row` for the margin `margin`. -/
def gainAt (gains : List α) (marginCount row margin : Nat) : α := gains[row * marginCount + margin]!

/-- Whether the row `row` has a gain above zero for some margin. -/
def rowUseful (zero : α) (gains : List α) (marginCount row : Nat) : Bool :=
  (List.range marginCount).any fun margin => !decide (gainAt gains marginCount row margin ≤ zero)

/-- Whether the row `stronger` dominates the row `weaker`. -/
def rowDominates (gains : List α) (marginCount stronger weaker : Nat) : Bool :=
  (List.range marginCount).all (fun margin =>
      decide (gainAt gains marginCount weaker margin ≤ gainAt gains marginCount stronger margin)) &&
    (decide (stronger < weaker) || (List.range marginCount).any fun margin =>
      !decide (gainAt gains marginCount stronger margin ≤ gainAt gains marginCount weaker margin))

/-- Whether the reduction keeps the row `row` of the group of the rows from `start` to `stop`. -/
def rowKept (zero : α) (gains : List α) (marginCount start stop row : Nat) : Bool :=
  rowUseful zero gains marginCount row && !(List.range' start (stop - start)).any fun other =>
    rowUseful zero gains marginCount other && rowDominates gains marginCount other row

/-- The kept rows of the group of the rows from `start` to `stop`, in order. -/
def keptRows (zero : α) (gains : List α) (marginCount start stop : Nat) : List Nat :=
  (List.range' start (stop - start)).filter (rowKept zero gains marginCount start stop)

/-- Kernel K9: the kept rows of every group, group after group. -/
def reduceCover (zero : α) (gains : List α) (marginCount : Nat) (bounds : List Nat) : List Nat :=
  (List.range (bounds.length - 1)).foldl
    (fun kept group => kept ++ keptRows zero gains marginCount bounds[group]! bounds[group + 1]!) []

end EBaMlKernels.CoverReduce
