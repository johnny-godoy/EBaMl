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
- `kernels/` is the Lake package of the Lean kernels that Python calls. It imports only core Lean, and the proofs
  import it, so that each theorem is about the code that runs.
- `vendor/lean-ieee754/` holds the vendored files of lean-ieee754 that prove the `Float` subtraction. Its `README.md`
  names the commit and the local change.
- `papers/style.typ` is the Typst style that all papers share. `papers/<topic>/paper.typ` is the paper of a topic.

CI runs `lake build` when the Lean files, the kernels, the vendored files or the pins change (`.github/workflows/proofs.yml`). To run the check by hand,
use the commands below.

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
