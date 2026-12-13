---
title: Implementation verification
description: What Verus proves about the Rust binding of the kernels, what Nagini proves about the Python code, and how to run both checks.
---

# Implementation verification

The Lean proofs of EBaMl are about the mathematics of each algorithm and about the Rust kernels that compute it. Some
code around the kernels is outside these proofs. Two other verifiers check that code against contracts:

- [Verus](https://github.com/verus-lang/verus) proves contracts of Rust code.
- [Nagini](https://github.com/marcoeilers/nagini) proves contracts of Python code.

A contract states what a function needs and what it gives: a precondition, a postcondition, a loop invariant or a
termination measure. The verifier proves that the code meets the contract for every input, not only for the inputs of a
test.

## What Verus proves

The crate `rust/guards` holds the code of the binding `ebaml.core._kernels` that the Lean proofs do not cover. Each
Lean refinement theorem of a kernel holds only for inputs that meet its hypotheses. The binding checks these hypotheses
before it calls the kernel. Verus proves that each check is exact.

| Function | Contract |
| --- | --- |
| `check_feature_bounds` | Accepts the inputs of kernels K3, K4 and K6 exactly when they meet `Bounds` of `FeatureValues.lean`, and the end of the last feature is inside the arrays. An error for a feature names a feature whose bound is broken. |
| `first_choice_outside` | Finds no choice exactly when every choice of kernels K7 and K8 is a row of the gains. Then the choices meet `Fits` of `CoverCheck.lean`. |
| `group_bounds_valid` | Is true exactly when the bounds of kernel K9 do not decrease and the last one is at most the number of rows. Then the bounds meet `Sorted` and `BoundsFit` of `CoverReduce.lean`. |
| `rows`, `columns` | Cut the flat output of kernels K11 and K13 into rows or columns, with each value at its place, or return nothing if the output has the wrong length. |

Verus also proves that no function of the crate panics, overflows an integer or reads past the end of a slice, for any
input. The binding is not verified, so the functions have no preconditions. Each one returns an error for an input that
it cannot use.

The crate uses the contract syntax of Verus through the crate `vstd`. A normal build erases the contracts, so the
binding runs the code that Verus proves.

## What Nagini proves

A Python module with contracts has comment lines that start with `# @`. Python skips them, so the contracts cost nothing
at run time, and the package does not import Nagini. One contract can run over several such lines.

```python
def stepped_position(position: int, edit_count: int, step: int) -> int | None:
    # @ Requires(0 <= position and position <= edit_count)
    # @ Ensures(Implies(Result() is not None, 0 <= Result() and Result() <= edit_count))
    target = position + step
    if not 0 <= target <= edit_count:
        return None
    return target
```

The check turns each contract comment into a statement of `nagini_contracts` in a copy of the module, and runs Nagini
on the copy. The copy keeps the line number of each line of the source.

| Module | Contract |
| --- | --- |
| `ebaml.edit.head_positions` | Each undo, redo and checkout of an edit session moves the head to a position from 0 to the number of edits. The checkout finds the first edit with the id, or proves that no edit has it. Each loop ends. |

## What is not proved

- **The PyO3 code.** The conversion of the NumPy arrays and the Python errors of `rust/binding` have no proof. Verus
  proves the checks that the binding calls, not the call itself.
- **The tools.** The proofs trust Verus, Nagini, the SMT solver Z3 and, for Nagini, the Viper backends.
- **Memory.** A `Vec` of `rust/guards` that cannot get memory stops the process. Verus does not model this case.
- **The subset of Nagini.** Nagini reads plain integers, lists, strings without slices and loops with an index. It does
  not read NumPy arrays, attrs classes or `Sequence` hints, so most of the package has no Nagini contracts.
- **The callers.** A contract holds for the function. A caller that does not use the result as the contract says is not
  checked, except by the unit tests.

## Run the checks

Nagini needs Java 11 or later. Run this command from the root of the repository:

```sh
uv run --only-group nagini python -m scripts.verification.nagini
```

Verus needs the release that `scripts/verification/verus.py` names, and its Rust toolchain. Put its `cargo-verus` on
the path, with its `z3` or with `VERUS_Z3_PATH` set. Then run this command:

```sh
uv run python -m scripts.verification.verus
```

The workflow `.github/workflows/verification.yml` runs both checks when the verified code, the scripts or the pins
change. The hook `check-verus-pins` checks that `rust/guards/Cargo.toml`, `Cargo.lock` and the Verus release name one
`vstd`.

## Add a contract

- **Python.** Write the function in the subset of Nagini, in a module of the layer that fits. Add `# @` lines for the
  preconditions and postconditions after the docstring, and for the invariants at the start of each loop. Give each
  loop the invariant `MustTerminate(<measure>)`, so that Nagini proves that it ends. The check finds the module
  without a list.
- **Rust.** Put the function in `rust/guards`, inside `verus!`, with no precondition. Call it from the binding. Call a
  lemma of `vstd` by its full path inside a `proof` block, because a normal build erases it.
- Break the code on purpose, check that the verifier fails, and restore the code. A contract that never failed may
  prove nothing.
