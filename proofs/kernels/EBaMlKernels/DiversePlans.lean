/-!
# Kernel K12: the reachable bins of a feature after a plan

The diverse plans of a counterfactual remove from the reachable bins each bin that an earlier plan moves a feature to,
as the code of GAM Coach does. Kernel K12 computes the reachable bins of one feature after one plan:

1. `usesBin`: whether the list of the bins of the changes of the feature holds `bin`.
2. `excludeBins`: for each bin, in order, whether it was reachable and the plan does not move the feature to it.

The definitions read Booleans and natural numbers only, so they need no number type. They are the Rust functions
`uses_bin` and `exclude_bins` of `rust/kernels`, and `EBaMlProofs.Kernels.DiversePlans` says that the Aeneas
translation computes them.
-/

namespace EBaMlKernels.DiversePlans

/-- Whether `used` holds `bin`. -/
def usesBin (used : List Nat) (bin : Nat) : Bool :=
  used.any fun value => value == bin

/-- The reachable bins after a plan that moves the feature to the bins `used`. -/
def excludeBins (reachable : List Bool) (used : List Nat) : List Bool :=
  (List.range reachable.length).map fun bin => reachable[bin]! && !usesBin used bin

end EBaMlKernels.DiversePlans
