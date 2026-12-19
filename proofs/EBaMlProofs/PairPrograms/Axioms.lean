import EBaMlProofs.PairPrograms.Linearization

/-!
# Axiom check

`lake build` prints the axioms of the main theorems.
The expected output for each is only `propext`, `Classical.choice` and `Quot.sound`.
-/

#print axioms EBaMlProofs.PairPrograms.one_hot_of_sum_one
#print axioms EBaMlProofs.PairPrograms.feasible_assignment
#print axioms EBaMlProofs.PairPrograms.cell_indicator
#print axioms EBaMlProofs.PairPrograms.cell_score_sum
