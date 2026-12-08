/-!
# Kernel K6: the view of a margin of a model with several classes

A model with several classes decides by its margins: the score of the winner minus the score of a rival. Kernels K3 to
K6 read one margin as if it were the score of a model with one output. The view of a margin gives each bin the score
of the winner minus the score of the rival, and the deviation of the winner plus the deviation of the rival. An EBM
stores no covariance between two classes, and the sum of the two deviations bounds the deviation of the difference for
every correlation (`EBaMlProofs.LocalExplanations.sd_sum_bound`).

The definition is generic over the number type. Its instance at `Float` is the arithmetic of the Rust function
`margin_view` of `rust/kernels`, and `EBaMlProofs.Kernels.MarginView.margin_view_eq` says that the Aeneas translation
computes `marginView` at `Float`.
-/

namespace EBaMlKernels.MarginView

/-- The scores and the deviations of one margin. -/
structure View (α : Type) where
  scores : List α
  deviations : List α

/-- Kernel K6 of a margin: the difference of the scores and the sum of the deviations of each bin. -/
def marginView {α : Type} [Add α] [Sub α] (winnerScores rivalScores winnerDeviations rivalDeviations : List α) :
    View α :=
  ⟨List.zipWith (· - ·) winnerScores rivalScores, List.zipWith (· + ·) winnerDeviations rivalDeviations⟩

end EBaMlKernels.MarginView
