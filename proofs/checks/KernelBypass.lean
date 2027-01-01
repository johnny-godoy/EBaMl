import Lean.AddDecl

/-!
# A false theorem that the axiom check accepts

This file is a negative test, and no library of `lakefile.toml` holds it. It adds a proof of `False` with the kernel
turned off, as the section "Validating a Lean Proof" of the Lean reference manual shows. Lean accepts the file, and
`#print axioms` reports no axiom. `scripts/verification/lean_kernels.py` exports the theorem and fails unless the
kernels reject it, so that a check that accepts everything does not pass.
-/

open Lean in
set_option debug.skipKernelTC true in -- the bypass that the kernels of `lake check` must find
run_meta
  addDecl <| .thmDecl {
    name := `falseIsTrue
    levelParams := []
    type := mkConst ``False
    value := mkConst ``True.intro
  }

/-- A false theorem with no axiom. -/
theorem falseSum : 2 + 2 = 5 := falseIsTrue.elim

#print axioms falseSum
