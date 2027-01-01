# Proofs

This directory holds the Lean 4 proofs of the exact mathematical claims of EBaMl, and one paper for each topic. A
claim in the code or the docs that says "optimal", "minimal" or "exact" must have a proof here. The rules for this
directory are in `.claude/rules/proofs.md`.

## Topics

| Topic | Claim | Lean | Paper |
| --- | --- | --- | --- |
| `GraphSimplification` | The greedy merge of `EBMGraph.simplify` (kernel K1) returns the one list of groups of its rule, and its floating-point test agrees with the test on the real numbers up to half a unit in the last place. | `EBaMlProofs/GraphSimplification/` | `papers/graph-simplification/paper.typ` |
| `LocalExplanations` | The sorting rules of `src/ebaml/local/` solve the minimum change required and the minimum sufficient reason exactly. | `EBaMlProofs/LocalExplanations/` | `papers/local-explanations/paper.typ` |
| `MulticlassScores` | Softmax depends only on the differences between the scores of the classes, and the graphs of a multiclass EBM keep its predictions. | `EBaMlProofs/MulticlassScores/` | `papers/multiclass-scores/paper.typ` |
| `Recourse` | An optimum of the integer program of a recourse plan is a cheapest plan, sorting is exact for unit costs, the weighted problem is NP-hard, and stricter settings never give a cheaper plan. | `EBaMlProofs/Recourse/` | `papers/recourse/paper.typ` |

## Layout

- `lakefile.toml`, `lean-toolchain` and `lake-manifest.json` pin one Lean and Mathlib release for all topics.
- `EBaMlProofs/<Topic>/` holds the Lean files of a topic. `Greedy.lean` is abstract, `Model.lean` is the model of the
  code, and `Axioms.lean` prints the axioms of the main theorems.
- `EBaMlProofs.lean` imports every topic file.
- `kernels/` is the Lake package of the Lean kernels: the specification of each kernel, in core Lean only.
- `EBaMlProofs/Kernels/` holds `Rust.lean`, the translation of the Rust kernels of `rust/kernels`, and one refinement
  theorem for each kernel that Python calls. `translate.sh` writes `Rust.lean` with Charon and Aeneas. Do not edit it
  by hand.
- `EBaMlProofs/Kernels/Witnesses.lean` applies the kernel theorems with the most hypotheses to a small input, so the
  hypotheses can hold together.
- `vendor/` holds the Lean files of Aeneas and of lean-ieee754. `COMMIT` names the upstream commit, `local.patch` holds
  the changes of EBaMl, and `vendor/check.sh` fails on any other difference.
- `statements.lock` holds a digest of each main theorem and of each definition that its statement uses.
- `checks/` holds two Lean files of the kernel check, which no library imports.
- `papers/style.typ` is the Typst style that all papers share. `papers/<topic>/paper.typ` is the paper of a topic.

CI runs `lake build` when the Lean files, the kernels, the vendored files or the pins change
(`.github/workflows/proofs.yml`), and then the check with independent kernels. It also compares the vendored files with
their commits, runs `translate.sh` again and fails if `Rust.lean` changes. To run the checks by hand, use the commands
below.

## Check the proofs

Install [elan](https://github.com/leanprover/elan), the Lean version manager. Then run these commands from a clean
clone:

```sh
cd proofs
lake exe cache get   # download the compiled Mathlib
lake build           # check every proof of every topic
```

The build must end with `Build completed successfully` and no line that starts with `error`. Each `#print axioms` line
must list only `propext`, `Classical.choice` and `Quot.sound`. If the cache server is not reachable, `lake build`
compiles the imported part of Mathlib from source. This takes tens of minutes.

## Check the proofs with independent kernels

`lake build` and `#print axioms` trust the process that ran the proofs. Code in a Lean file can add a theorem that the
kernel never checked, and then both accept it. `checks/KernelBypass.lean` proves `2 + 2 = 5` in this way. So a second
check exports every proof to a text file, and replays the file in each kernel that Lean ships. Four of them are not
written by the authors of Lean's kernel: `lean4lean`, `nanoda`, `con-leche` and `con-ron`.

Install `bubblewrap`, because each kernel runs in a sandbox. After `lake build`, run this command from the root of the
repository. It takes a few minutes:

```sh
uv run --only-group lean python -m scripts.verification.lean_kernels
```

The check also compares the statements with `statements.lock`. A kernel proves that a proof fits its statement. It
cannot tell whether someone made the statement weaker, or a definition under it. If you change a statement on purpose,
run the command with `--update-lock`, and review each changed line of the file as a change of a claim.

The check does not show that a statement says what the paper says, or that the model fits the Python code. A person
reviews the first, and the unit tests guard the second.

## Translate the Rust kernels

Build Charon and the Aeneas fork at the commits that the appendix of `papers/graph-simplification/paper.typ` names.
Then run this command from the root of the repository:

```sh
CHARON=<path to charon> AENEAS=<path to aeneas> proofs/translate.sh
```

If you change `rust/kernels`, commit the new `Rust.lean` with the change, and fix each refinement proof that fails.

## Build a paper

Install [Typst](https://github.com/typst/typst) 0.15 or later. Then run, for example:

```sh
cd proofs
typst compile --root papers papers/local-explanations/paper.typ   # writes paper.pdf next to the source
```

The appendix of each paper has the versions, the expected output and a table from each statement to its Lean theorem.

## Add a topic

1. Add `EBaMlProofs/<Topic>/` with the Lean files, and one `import` for each file in `EBaMlProofs.lean`.
2. Add `papers/<topic>/paper.typ` and `references.yml`. Start with `#import "/style.typ": *`.
3. Add a row to the table above.
