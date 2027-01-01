# Vendored lean-ieee754

This directory holds 17 files of [lean-ieee754](https://github.com/tunnellm/lean-ieee754), at the commit in `COMMIT`,
under the Apache License 2.0 (`LICENSE`), and one file of EBaMl. The files
prove that the subtraction of Lean's `Float` is the IEEE 754 subtraction with rounding to the nearest value
(`float_sub_equiv` in `FP/Native/Subtraction.lean`). The topic `GraphSimplification` of `proofs/` uses this theorem.

The files are the import closure of `FP/Native/Subtraction.lean` and of `FP/Native/Residuals.lean`. One file differs
from the upstream commit, so that it builds with Lean `v4.35.0` and the Mathlib of `proofs/`. `local.patch` holds the
change, and `proofs/vendor/check.sh` fails on any other difference:

- `FP/Native/Unpack.lean`: in `unpack_mantissa_toNat`, `all_goals omega` closes the two goals that `congr 2` leaves.
  In `unpack_exponent_toNat`, a `simp` call with `BitVec.extractLsb'_toNat` and `Nat.shiftRight_eq_div_pow` replaces
  `congr 2` and `omega`, which cannot see through the bit extraction.

`FP/Native/Division.lean` is not part of lean-ieee754. EBaMl wrote it, with the definitions and theorems of the
vendored files. It proves that the division of Lean's `Float` is the IEEE 754 division with rounding to the nearest
value (`float_div_equiv`). The theorem needs a divisor that is not zero and an exact quotient below the overflow
threshold. A nonzero quotient below the smallest subnormal number makes the integer quotient of the core model zero.
The vendored theorems of `FP/Native/Accuracy.lean` need a positive mantissa, so `Division.lean` proves this case
alone. `float_div_tiny` states the result of the case: zero up to half of the smallest subnormal number, and the
smallest subnormal number with the sign of the quotient above it.

To update the files, write the newer commit in `COMMIT`, copy the same files, apply `local.patch` if it is still necessary, and run
`lake build` in `proofs/`. The axioms of the theorems that `proofs/` uses are checked in
`EBaMlProofs/GraphSimplification/Axioms.lean`.
