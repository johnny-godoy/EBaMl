# Vendored lean-ieee754

This directory holds 17 files of [lean-ieee754](https://github.com/tunnellm/lean-ieee754), at commit
`529ed78d9b8cda5592e3cad3849ecfff52c7ece3`, under the Apache License 2.0 (`LICENSE`). The files prove that the
subtraction of Lean's `Float` is the IEEE 754 subtraction with rounding to the nearest value (`float_sub_equiv` in
`FP/Native/Subtraction.lean`). The topic `GraphSimplification` of `proofs/` uses this theorem.

The files are the import closure of `FP/Native/Subtraction.lean` and of `FP/Native/Residuals.lean`. One file differs
from the upstream commit, so that it builds with Lean `v4.35.0` and the Mathlib of `proofs/`:

- `FP/Native/Unpack.lean`: in `unpack_mantissa_toNat`, `all_goals omega` closes the two goals that `congr 2` leaves.
  In `unpack_exponent_toNat`, a `simp` call with `BitVec.extractLsb'_toNat` and `Nat.shiftRight_eq_div_pow` replaces
  `congr 2` and `omega`, which cannot see through the bit extraction.

To update the files, copy the same files from a newer commit, apply the change above if it is still necessary, and run
`lake build` in `proofs/`. The axioms of the theorems that `proofs/` uses are checked in
`EBaMlProofs/GraphSimplification/Axioms.lean`.
