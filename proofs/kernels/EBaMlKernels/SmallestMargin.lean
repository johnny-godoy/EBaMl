/-!
# Kernel K5: the choice of the margin

A decision with several margins fails when one margin fails. Kernel K3 gives the answer of each margin: whether a change
flips it, the number of features of the change, and whether the answer is certified. Kernel K5 chooses the first margin
whose answer has the fewest features (`smallestMargin`), and tests that the answer of every margin is certified
(`allCertified`).

The loop of the Rust code runs from the last margin to the first. A margin replaces the choice when it has an answer
with at most the features of the choice, so the first margin wins on a tie (`chooseStep`).
-/

namespace EBaMlKernels.SmallestMargin

/-- The margin `margin` has an answer, and the choice has none or has at least the features of `margin`. -/
def improves (found : List Bool) (counts : List Nat) (choice : Option Nat) (margin : Nat) : Bool :=
  found[margin]! && match choice with
    | none => true
    | some best => decide (counts[margin]! ≤ counts[best]!)

/-- One step of the loop: the margin `margin` replaces the choice if it improves it. -/
def chooseStep (found : List Bool) (counts : List Nat) (choice : Option Nat) (margin : Nat) : Option Nat :=
  if improves found counts choice margin then some margin else choice

/-- The first of the first `marginCount` margins whose answer has the fewest features, or `none` if no margin has an
answer. -/
def smallestMargin (found : List Bool) (counts : List Nat) (marginCount : Nat) : Option Nat :=
  (List.range marginCount).reverse.foldl (chooseStep found counts) none

/-- The answer of each of the first `marginCount` margins is certified. -/
def allCertified (certified : List Bool) (marginCount : Nat) : Bool :=
  (List.range marginCount).all fun margin => certified[margin]!

end EBaMlKernels.SmallestMargin
