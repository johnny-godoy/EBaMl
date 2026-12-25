---
title: Proof of the pair-term programs
description: What the Lean proof shows about the cell variables of the integer programs for a model with pair terms.
---

# Proof of the pair-term programs

The local explanations of a model with pair terms come from integer programs. A program has one binary variable for
each atom of each feature, and one for each cell of each pair term. This page states what a proof shows about these
variables, and where to read it.

<p><a href="proofs/pair-programs.pdf">Read the paper (PDF)</a></p>

## What is proved

- **One atom.** Binary atom variables that add up to one pick exactly one atom.
- **Every assignment is a solution.** The indicator of the chosen atoms and of their cell satisfies the equations that
  tie the cell variables to the atom variables.
- **Every solution is an assignment.** If the variables satisfy the equations, the cell variables are the indicator of
  the cell of the chosen atoms.
- **The score.** For every solution, the sum of the cell variables times the cell scores is the score of that cell.

## What is not proved

- The solver. A search reports `SOLVER_PROOF` when the solver proves the optimum, and `UNPROVED` at the time limit.
- The search for a sufficient reason, which adds one cut for each counterexample. Its soundness and its end are not proved.
- The reduction of the atoms before a search for a plan. A test compares it with a list of every plan on small models.
- The pruning of atoms, and the strict margins that the code checks in Python after the solver.
- Floating point. The proof is over the real numbers.

## How the proof is checked

A Lean 4 library checks each statement with the Mathlib library. The paper names the Lean theorem of each statement.
Its appendix gives the commands to repeat the check. A CI job repeats it when the Lean files change.

- [Lean files](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/EBaMlProofs/PairPrograms)
- [Typst source of the paper](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/papers/pair-programs)

<p><a href="proofs/pair-programs.pdf">Open the paper (PDF) in its own page</a></p>

<iframe
  src="proofs/pair-programs.pdf"
  title="The proof of the pair-term programs, as a PDF"
  loading="lazy"
  style="width: 100%; height: 80vh; border: 1px solid var(--md-default-fg-color--lightest, #ccc);"
></iframe>
