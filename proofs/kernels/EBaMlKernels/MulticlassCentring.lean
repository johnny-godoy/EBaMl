/-!
# Kernel K13: the centring of the scores of a multiclass graph

`EBMGraph.from_ebm` subtracts from the score of each class the mean of the scores of its bin over the classes. Kernel
K13 computes the centred scores in two steps:

1. `rowMeans`: the mean of each bin. The scores are `width` values for each bin, one for each class. The sum of a bin
   adds the scores from the first class to the last, starting at `zero`, and the mean is the sum divided by `count`,
   the number of classes as a number.
2. `centreRows`: each score minus the mean of its bin, in the order of the scores.

The order of the sum is a choice of the kernel: NumPy adds in the same order for fewer than 8 classes. The definitions
are generic over the number type. Their instances at `Float` are the Rust functions `row_means` and `centre_rows` of
`rust/kernels`, and `EBaMlProofs.Kernels.MulticlassCentring` says that the Aeneas translation computes them.
-/

namespace EBaMlKernels.MulticlassCentring

variable {α : Type} [Add α] [Sub α] [Div α] [Inhabited α]

/-- The sum of `scores[start]` to `scores[stop - 1]`, added from left to right, from `sum`. -/
def sumScores (scores : List α) (start stop : Nat) (sum : α) : α :=
  (List.range' start (stop - start)).foldl (fun total index => total + scores[index]!) sum

/-- The mean of each bin: the sum of its `width` scores over `count`. -/
def rowMeans (zero : α) (scores : List α) (width : Nat) (count : α) : List α :=
  (List.range (scores.length / width)).map fun row =>
    sumScores scores (row * width) (row * width + width) zero / count

/-- Each score minus the mean of its bin. -/
def centreRows (scores means : List α) (width : Nat) : List α :=
  (List.range scores.length).map fun index => scores[index]! - means[index / width]!

end EBaMlKernels.MulticlassCentring
