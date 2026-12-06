---
title: Proof of the graph simplification
description: What the Lean proof shows about the merge of neighbouring bins in EBMGraph.simplify, in floating point.
---

# Proof of the graph simplification

`EBMGraph.simplify` merges neighbouring bins before an LLM reads a graph. The first bin opens a group. Each next bin
joins the open group if each of its scores is within the threshold of the score of the first bin of the group. The
merge runs as compiled Rust code (kernel K1). This page states what a proof shows about that code, and where to read
it.

<p><a href="proofs/graph-simplification.pdf">Read the paper (PDF)</a></p>

## What is proved

- **Structure.** For every closeness test, the merge returns the one list of group starts that has these properties:
  the starts increase, the first bin is a start, and a later bin opens a group exactly when it is not close to the
  first bin of the open group.
- **No split of close bins.** A bin that opens a group differs from the first bin of the group before it by more than
  the threshold in at least one class, in exact arithmetic on the scores.
- **No merge of far bins.** A bin inside a group differs from the first bin of the group, in each class, by at most the
  threshold plus half a unit in the last place of the difference. For a difference `d` of normal size, half a unit
  is at most `|d| · 2⁻⁵³`.
- **The Rust code.** The Lean translation of the Rust function does not fail, and it returns the list of the merge.
  It reads the scores of each bin from the right positions of the array that Python passes.

The proof is about the floating-point code that runs, not about a version in real numbers. It uses a proof from the
library [lean-ieee754](https://github.com/tunnellm/lean-ieee754) that the subtraction of Lean's `Float` rounds to the
nearest value, and it proves that the comparison of `Float` follows the order of the real numbers.

## What is not proved

- The threshold. Python computes it with rounding. The proof is about the threshold that the Rust code receives.
- NaN and infinity. The proof assumes finite scores. A unit test checks that a NaN in any class opens a group.
- The translation. Charon and [Aeneas](https://github.com/AeneasVerif/aeneas) translate the Rust code to Lean. The
  proof trusts that the translation is faithful. The translation of `f64` comes from a fork of Aeneas.
- The compiled code. The proof is about the logical model of `Float` in Lean. It trusts that the `f64` operations of
  the platform follow IEEE 754, and that the compiler, PyO3 and the binding pass the arrays without change.

## How the proof is checked

A Lean 4 library checks each statement with the Mathlib library. The paper names the Lean theorem of each statement.
Its appendix gives the commands to repeat the check. A CI job repeats it when the Lean files, the kernels or the
vendored files change. A second CI job translates the Rust code again, and fails if the result differs from the Lean
file that the proof reads.

- [Lean files](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/EBaMlProofs/GraphSimplification)
- [Lean code of the kernel](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/kernels)
- [Rust code of the kernel](https://github.com/johnny-godoy/EBaMl/tree/main/rust/kernels)
- [Proof that the Rust code refines the Lean kernel](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/EBaMlProofs/Kernels)
- [Typst source of the paper](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/papers/graph-simplification)

<p><a href="proofs/graph-simplification.pdf">Open the paper (PDF) in its own page</a></p>

<iframe
  src="proofs/graph-simplification.pdf"
  title="The proof of the graph simplification, as a PDF"
  loading="lazy"
  style="width: 100%; height: 80vh; border: 1px solid var(--md-default-fg-color--lightest, #ccc);"
></iframe>
