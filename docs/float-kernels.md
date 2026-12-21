---
title: Float kernels
description: Which algorithms of EBaMl run as compiled Rust code, what a Lean proof shows about each one, and what the status FLOAT_NEAR_TIE means.
---

# Float kernels

A kernel is a small Rust function that EBaMl calls for one algorithm that a Lean proof covers. The package ships the
kernels in one compiled module, `ebaml.core._kernels`. Python code calls a kernel only through `ebaml.core.kernels`,
`ebaml.core.cover_kernels` or `ebaml.core.model_kernels`. No Python version of a kernel exists, and no setting selects one.

## Why kernels exist

A proof about an algorithm is a proof about a model of the code. If the model works over the real numbers, the code can
still differ from it, because the code rounds each operation. A kernel closes this gap in three steps.

1. The algorithm is written once in Lean, for any number type. This is the specification.
2. The specification at the real numbers meets the theorems of the proof papers.
3. A theorem links the specification at `Float` (IEEE 754 doubles) to the one at the real numbers. A value gets an
   error bound. A discrete answer, such as a set of features, gets a gap condition: if every number that the code
   compares is far enough from its boundary, the `Float` run takes the same branches as the real run.

A last theorem, `<kernel>_spec`, links the Rust code to the `Float` specification. Charon and Aeneas translate the Rust
code to Lean, and the theorem shows that the translation does not fail and returns the value of the specification. So
the code never panics, never overflows, and meets the theorems of the papers.

## The kernels

| Kernel | What it computes | Python wrapper | Paper |
| --- | --- | --- | --- |
| K1 | The groups of neighbouring bins that the graph simplification merges. | `group_starts` | [Graph simplification](graph-simplification-proof.md) |
| K2 | The score of each bin moved by `deviation_weight` standard deviations. | `robust_scores` | [Local explanations](local-explanations-proof.md) |
| K3, K4 | The smallest change that flips a decision, and the smallest sufficient reason, for one margin. | `threshold_search` | [Local explanations](local-explanations-proof.md) |
| K5 | The margin with the fewest changes, for a decision with several margins. | `smallest_margin` | [Local explanations](local-explanations-proof.md) |
| K6 | The gain of each bin, and the scores and deviations of a margin. | `gain_table`, `alternative_gains`, `margin_view` | [Local explanations](local-explanations-proof.md) |
| K7 | The check of a set of picks in a covering problem. | `cover_check` | [Local explanations](local-explanations-proof.md) |
| K8 | The removal of the picks that a covering set does not need. | `prune_cover` | [Local explanations](local-explanations-proof.md) |
| K9 | The reduction of a covering problem. | `reduce_cover` | [Local explanations](local-explanations-proof.md) |
| K10 | The status of a covering set and the lower bound of the cost. | `cover_status`, `cost_bound` | [Local explanations](local-explanations-proof.md) |
| K11 | The linear model that the MIP solver reads, and the picks that EBaMl reads back. | `scaled_rows`, `scaled_needs`, `picked` | [Recourse plans](recourse-proof.md) |
| K12 | The reachable bins after each plan of a list of diverse plans. | `exclude_bins` | [Recourse plans](recourse-proof.md) |
| K13 | The centring of the scores of a multiclass graph. | `centre_rows` | [Multiclass scores](multiclass-scores-proof.md) |

The Lean files are in `proofs/kernels` (the specifications) and `proofs/EBaMlProofs/Kernels` (the proofs). The Rust
code is in `rust/kernels`. The file `proofs/EBaMlProofs/Kernels/Rust.lean` is the generated translation, and a CI job
checks that it matches the Rust code.

## What a reader of an explanation sees

Most kernels change no visible result. They only give the proofs a hold on the code. Two effects are visible.

- **The status `FLOAT_NEAR_TIE`.** A search can meet a sum that is too close to its threshold for the rounding of the
  arithmetic to decide the side. Then the gap condition fails. The result is still the answer of the code, but it
  claims no guarantee. `MinimalityStatus.is_optimal` is false, the lower bound is zero, and the text of the explanation
  does not call the set the smallest. A failed gap condition never proves that a smaller set exists. It only means that
  the proof does not apply.
- **The status `INPUT_OUTSIDE_PROVED_RANGE`.** With `EBAML_UNPROVEN_INPUTS=warn`, a search runs on a number that is
  larger than 2^900 in size. The proofs do not cover such a run, so the gap condition says nothing. The result has the
  status `INPUT_OUTSIDE_PROVED_RANGE` in place of `FLOAT_NEAR_TIE`, with the same effects on `is_optimal`, the lower
  bound and the text.
- **The error of a rounded value.** The numbers that cross into a prompt are rounded values. The papers bound the
  distance of each one to the exact value of the model.

A kernel whose error bound holds for finite numbers of a limited size rejects other input. A model with a score or a
standard deviation that is not finite, or that is larger than 2^500 in size, raises `UnsupportedModelError`.

## Platforms

`ebaml` ships wheels with the compiled kernels for these platforms, each tagged `cp312-abi3`:

- Linux on x86-64 and on arm64 (glibc)
- macOS on arm64 and on x86-64
- Windows on x86-64

CI builds each wheel and runs the unit suite on it. An install from the source distribution builds the kernels and
needs a Rust toolchain.

On Linux with arm64, the package installs OR-Tools 9.15 for Python 3.12 to 3.14, because OR-Tools 10 has no wheel for
that platform. Python 3.15 on Linux with arm64 has no OR-Tools wheel at all.

## What is not proved

- **The Aeneas fork.** Upstream Aeneas has no model of `f64`. The translation uses the fork `michaeljancsy/aeneas`.
  `proofs/vendor/aeneas` holds the Lean files of the fork at the commit in `COMMIT`, and a CI job checks that they match.
  The bridge between `Float` and the real numbers is a separate library, `lean-ieee754`, vendored in
  `proofs/vendor/lean-ieee754`. It has one author and no journal has reviewed it. The limits of each paper say so.
- **The toolchain.** The proofs trust rustc, PyO3 and the machine to round as IEEE 754 says. rustc does not fuse
  `a * b + c` and does not reorder float operations.
- **The softmax.** `MulticlassClassifier.predict` uses `exp`, which IEEE 754 does not require to be correctly rounded,
  so the result depends on the math library of the platform. The theorems about the softmax stay at the real numbers.
- **The solvers.** The MIP and LP solvers (OR-Tools, HiGHS, GLOP, SCIP, CP-SAT) and the LP value of the lower bound.
  The kernels check what a solver returns (K7, K11), but no theorem covers what the solver did.
- **The greedy and the local search.** The picks of the greedy and the moves of the local search have no theorem. Only
  their check (K7) and their removal pass (K8) are kernels.
- **Sampled estimates.** `completions.py`, the cost strategies of `costs.py`, and `RecourseOptions.restrict` with
  `ValueRange` and `Levels`.
- **The hardness theorems.** They are about the problems, not about a function.
- **Some Python arithmetic.** The new scores of a change and the delta of each `Change` are computed in Python. No
  prompt claims a property of them.
- **The last digit of a centred score.** For a multiclass model with 8 classes or more, kernel K13 adds the scores from
  the first class to the last, so the last digit of a centred score can differ from the digit that a pairwise sum
  gives. The proof bounds the difference of two classes in one bin.

## Where to read more

Each paper that covers a kernel has a section on its floating-point refinement. The section gives the gap condition or
the error bound, and a table from each symbol to its Lean name, its Rust function and its Python wrapper. The pages of
the proofs link the papers and their Lean files, and each page says how to repeat the check.

The binding checks the hypotheses of each refinement theorem before it calls a kernel. Verus proves that these checks
are exact, as [Implementation verification](implementation-verification.md) says.

## Add a kernel

Use K1 as the template. Each kernel has these parts:

| Part | File |
| --- | --- |
| Lean specification, for any number type, in core Lean only | `proofs/kernels/EBaMlKernels/<Kernel>.lean` |
| Theorems at the real numbers and the float refinement | `proofs/EBaMlProofs/<Topic>/` |
| Rust kernel, in the subset that Aeneas accepts | `rust/kernels/src/lib.rs` |
| Lean translation, written by `proofs/translate.sh` and never edited | `proofs/EBaMlProofs/Kernels/Rust.lean` |
| Refinement theorem `<kernel>_spec` and its loop lemmas | `proofs/EBaMlProofs/Kernels/<Kernel>.lean` |
| Axiom check | `proofs/EBaMlProofs/Kernels/Axioms.lean` |
| PyO3 function | `rust/binding/src/lib.rs` |
| Check of the hypotheses of the refinement theorem, with Verus contracts | `rust/guards/src/lib.rs` |
| Type stub of the compiled module | `src/ebaml/core/_kernels.pyi` |
| Python wrapper, the one way to call the kernel | `src/ebaml/core/kernels.py`, `src/ebaml/core/cover_kernels.py` or `src/ebaml/core/model_kernels.py` |
| Contract test of the crossing (`CALLED`) | `tests/contract/test_kernel_translation.py` |

1. Write the specification with the order of operations of the Python code, and write that order in its docstring.
2. Prove that the specification at the real numbers meets the theorems of the paper. Do not weaken a theorem to fit the code.
3. Prove the gap condition or the error bound from `Float` to the real numbers.
4. Write the Rust function with `while` loops over indices. Do not call `mul_add` or a fast-math intrinsic. Run
   `proofs/translate.sh` and check that Aeneas accepts the code.
5. Prove `<kernel>_spec`. Every `#print axioms` line must list only `propext`, `Classical.choice` and `Quot.sound`.
6. Call the kernel from its Python function and delete the Python arithmetic. Add a unit test that shows the status
   `FLOAT_NEAR_TIE` for a result whose gap condition fails.
7. Update the paper and its page, then run the checks of `CLAUDE.md`.
