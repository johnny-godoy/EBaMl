import EBaMlProofs.PolynomialTime.Choice

/-!
# Axiom check

`lake build` prints the axioms of the main theorems.
The expected output for each is only `propext`, `Classical.choice` and `Quot.sound`.
-/

#print axioms EBaMlProofs.PolynomialTime.Composition.comp_nonempty
#print axioms EBaMlProofs.PolynomialTime.polynomialTime
#print axioms EBaMlProofs.PolynomialTime.PolyTime.efficient
#print axioms EBaMlProofs.PolynomialTime.length_treeCode
#print axioms EBaMlProofs.PolynomialTime.pair_efficient
#print axioms EBaMlProofs.PolynomialTime.mem_NP
#print axioms EBaMlProofs.PolynomialTime.mem_NP_of_choice
