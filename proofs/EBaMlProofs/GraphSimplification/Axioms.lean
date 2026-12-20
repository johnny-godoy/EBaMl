import EBaMlProofs.GraphSimplification.Greedy
import EBaMlProofs.GraphSimplification.FloatOrder
import EBaMlProofs.GraphSimplification.Model

/-!
# Axiom check

`lake build` prints the axioms of the main theorems of the graph simplification and of the theorems of the vendored
lean-ieee754 bridge that they use. The expected output for each is only `propext`, `Classical.choice` and
`Quot.sound`.
-/

#print axioms FP.Native.float_sub_equiv
#print axioms EBaMlProofs.GraphSimplification.Greedy.groupStarts_isGreedy
#print axioms EBaMlProofs.GraphSimplification.Greedy.isGreedy_unique
#print axioms EBaMlProofs.GraphSimplification.Greedy.isGreedy_iff
#print axioms EBaMlProofs.GraphSimplification.FloatOrder.float_le_iff
#print axioms EBaMlProofs.GraphSimplification.FloatOrder.representable_of_floatValue
#print axioms EBaMlProofs.GraphSimplification.Model.rowsClose_real_iff
#print axioms EBaMlProofs.GraphSimplification.Model.rowsClose_real_iff_columns
#print axioms EBaMlProofs.GraphSimplification.Model.rowsClose_float_of_real
#print axioms EBaMlProofs.GraphSimplification.Model.rowsClose_float_bound
#print axioms EBaMlProofs.GraphSimplification.Model.float_groups
#print axioms FP.Native.float_div_equiv
#print axioms FP.Native.float_div_tiny
#print axioms EBaMlProofs.GraphSimplification.FloatOrder.div_value
