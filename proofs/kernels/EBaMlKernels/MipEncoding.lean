import EBaMlKernels.ThresholdSearch

/-!
# Kernel K11: the encoding of a covering problem as a linear model, and the decoding of a solution

Kernel K11 computes the numbers of the linear model of a covering problem, and reads the picks of a solution:

1. `scaledCoefficient`: the gain of a choice at a margin divided by the scale of the margin, or `zero` when the size of
   the quotient is below `noise`.
2. `scaledRows`: the coefficient of each gain. The gain of choice `choice` at margin `margin` has the position
   `choice * scales.length + margin`, so the scale of the gain at `index` is `scales[index % scales.length]`.
3. `scaledNeeds`: the least value of each scaled margin, `epsilon` minus the worst case divided by the scale.
4. `picked`: the positions of the values of a solution that are not at most `threshold`.

The definitions are generic over the number type. Their instances at `Float` are the Rust functions
`scaled_coefficient`, `scaled_rows`, `scaled_needs` and `picked` of `rust/kernels`, and `EBaMlProofs.Kernels.MipEncoding`
says that the Aeneas translation computes them.
-/

namespace EBaMlKernels.MipEncoding

open EBaMlKernels.ThresholdSearch

variable {α : Type} [Sub α] [Div α] [LE α] [DecidableRel (α := α) (· ≤ ·)] [Inhabited α]

/-- The coefficient of one gain. -/
def scaledCoefficient (zero gain scale noise : α) : α :=
  if noise ≤ magnitude zero (gain / scale) then gain / scale else zero

/-- The coefficient of each gain. -/
def scaledRows (zero : α) (gains scales : List α) (noise : α) : List α :=
  (List.range gains.length).map fun index =>
    scaledCoefficient zero gains[index]! scales[index % scales.length]! noise

/-- The least value of each scaled margin. -/
def scaledNeeds (worst scales : List α) (epsilon : α) : List α :=
  (List.range worst.length).map fun margin => epsilon - worst[margin]! / scales[margin]!

/-- The positions of the values above `threshold`. -/
def picked (values : List α) (threshold : α) : List Nat :=
  (List.range values.length).filter fun index => !decide (values[index]! ≤ threshold)

end EBaMlKernels.MipEncoding
