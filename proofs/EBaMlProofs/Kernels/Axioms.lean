import EBaMlProofs.Kernels.GroupStarts
import EBaMlProofs.Kernels.RobustScores

/-!
# Axiom check

`lake build` prints the axioms of the refinement theorem of each Rust kernel and of its corollary. The expected output
for each is only `propext`, `Classical.choice` and `Quot.sound`.
-/

#print axioms EBaMlProofs.Kernels.GroupStarts.group_starts_spec
#print axioms EBaMlProofs.Kernels.GroupStarts.rust_float_groups
#print axioms EBaMlProofs.Kernels.RobustScores.robust_scores_spec
#print axioms EBaMlProofs.Kernels.RobustScores.rust_robust_scores_error
