import EBaMlKernels.ThresholdSearch

/-!
# Kernel K7: the check of a set of picks of a covering problem

A covering problem has margins and alternatives (`Covering.lean` and the recourse paper of the proofs). A set of picks
is sufficient when, for each margin, the worst case plus the gains of the picks is above zero. Kernel K7 computes:

1. The total of each margin: the worst case, plus the gain of each pick in the order of the picks. The gain of the
   pick `choice` for the margin `margin` is `gains[choice * marginCount + margin]`.
2. The largest size of a total or of a partial sum, over the margins in order.
3. Whether every total is above zero. The test is "not at most zero", because the float bridge of the proofs decides
   `≤`.
4. Whether every total is farther from zero than the tolerance `slack * largest + floor`. A certified check gives the
   sign of the exact sum of each margin.

The definition is generic over the number type. Its instance at `Float` is the arithmetic of the Rust function
`cover_check` of `rust/kernels`, and `EBaMlProofs.Kernels.CoverCheck.cover_check_spec` says that the Aeneas translation
computes `coverCheck` at `Float`.
-/

namespace EBaMlKernels.CoverCheck

open EBaMlKernels.ThresholdSearch

variable {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)]

/-- The total of one margin so far, and the largest size of a value. -/
structure Total (α : Type) where
  total : α
  largest : α

/-- One pick added to the total of the margin `margin`. -/
def addStep [Inhabited α] (zero : α) (gains : List α) (marginCount margin : Nat) (state : Total α) (choice : Nat) :
    Total α :=
  let total := state.total + gains[choice * marginCount + margin]!
  ⟨total, widen zero state.largest total⟩

/-- The total of the margin `margin`: its worst case plus the gains of the picks, in the order of the picks. -/
def marginTotal [Inhabited α] (zero : α) (worst gains : List α) (marginCount : Nat) (choices : List Nat)
    (margin : Nat) (largest : α) : Total α :=
  choices.foldl (addStep zero gains marginCount margin) ⟨worst[margin]!, widen zero largest worst[margin]!⟩

/-- The totals of the margins so far, and the largest size of a value. -/
structure Totals (α : Type) where
  margins : List α
  largest : α

/-- The total of the margin `margin`, appended to the state. -/
def totalsStep [Inhabited α] (zero : α) (worst gains : List α) (marginCount : Nat) (choices : List Nat)
    (state : Totals α) (margin : Nat) : Totals α :=
  let total := marginTotal zero worst gains marginCount choices margin state.largest
  ⟨state.margins ++ [total.total], total.largest⟩

/-- The totals of all margins, in order. -/
def totals [Inhabited α] (zero : α) (worst gains : List α) (marginCount : Nat) (choices : List Nat) : Totals α :=
  (List.range marginCount).foldl (totalsStep zero worst gains marginCount choices) ⟨[], zero⟩

/-- The answer of the check. -/
structure Check (α : Type) where
  margins : List α
  sufficient : Bool
  certified : Bool
  largest : α

/-- Kernel K7: the totals of the margins, whether every total is above zero, whether every total is clear of zero by
the tolerance, and the largest size of a value. -/
def coverCheck [Inhabited α] (zero : α) (worst gains : List α) (marginCount : Nat) (choices : List Nat)
    (slack floor : α) : Check α :=
  let run := totals zero worst gains marginCount choices
  let tolerance := slack * run.largest + floor
  ⟨run.margins, run.margins.all (fun total => !decide (total ≤ zero)),
    run.margins.all (fun total => !decide (magnitude zero total ≤ tolerance)), run.largest⟩

end EBaMlKernels.CoverCheck
