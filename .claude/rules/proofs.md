# Proofs of mathematical claims

An exact mathematical claim in the code, the docs or a prompt needs a machine-checked proof. Words such as "optimal",
"minimal", "exact", "guaranteed" and "equivalent" mark such a claim. Without a proof, the claim is a hope, and a reader
cannot tell it from a fact. `proofs/` holds the proofs. The first topic, `LocalExplanations`, is the template for the
next ones.

## When to prove

- A new or changed claim of this kind needs a proof in the same change. Ask the user first when the proof looks large.
- If no proof exists yet, remove the strong word, or say in the docstring that the claim is not proved. Do not leave an
  unproved claim in a docstring that sounds proved.
- A claim about floating point, sampling or a library's tie-breaking is out of scope. Write that in the paper limits.

## Layout

One Lake project serves all topics. Add a topic. Do not add a project.

| Path | Content |
| --- | --- |
| `proofs/EBaMlProofs/<Topic>/` | The Lean files of the topic: an abstract file that knows nothing about the code (`Greedy.lean`), a model file (`Model.lean`) and `Axioms.lean`. |
| `proofs/EBaMlProofs.lean` | One `import` per topic file. |
| `proofs/papers/<topic>/paper.typ` | The paper of the topic, with its `references.yml`. |
| `proofs/papers/style.typ` | The shared Typst style. Extend it. Do not copy it into a paper. |

- Name Lean files and namespaces `EBaMlProofs.<Topic>.<File>`. Use `UpperCamelCase` for `<Topic>` and `kebab-case` for
  the paper directory.
- Pin Lean and Mathlib to one release in `proofs/lean-toolchain` and `proofs/lakefile.toml`, and commit
  `proofs/lake-manifest.json`. Change the pin in a change of its own, and rebuild every topic.
- Write the Lean code by `lean.md`: the linters of Mathlib, the size and line limits, and a reason for each
  workaround. A warning fails the job `lake build`.
- Use no `sorry`, `admit` or new `axiom`. `Axioms.lean` runs `#print axioms` on the main theorems. The only expected
  axioms are `propext`, `Classical.choice` and `Quot.sound`.
- State "the first k with" through hypotheses. Do not use `Nat.find`. The statements then stay close to the code.

## Steps

1. Read the code and write the model from it, line by line. The code wins over any text. If the model differs from the
   docstring or from the request, prove the code and report the difference to the user as an open question. Do not
   change the code to match a proof, unless the user asks.
2. Prove the abstract result first, then apply it in the model file.
3. Write the paper from the template: claims and scope, model with a table from each symbol to the function and expression of the code, the
   abstract result, the application, limits, computer check, references, and an appendix. Cite the Lean name and file
   next to each statement. The appendix has the commit, the versions, the commands from a clean clone, the expected output
   and a table from each statement to its Lean theorem.
   Name functions and expressions of the code. Do not cite line numbers, because they go stale with the next change.
   Do not describe the writing style of the paper inside the paper.
4. Commit the Lean files first. Write that commit in the appendix as the commit that the proof was checked at. Then
   commit the paper. Commit the Typst source only, not a PDF.
5. Point the docstring of the covered code to the paper in one sentence. Add a docs page `docs/<topic>-proof.md` with
   the same parts as `docs/local-explanations-proof.md`: the link to `proofs/<topic>.pdf`, what is proved, what is not
   proved, how the proof is checked (links to the Lean files and the Typst source), and an `<iframe>` of the PDF at the
   end, so the reader sees the paper on the page. `scripts/docs/build.py` compiles each
   `proofs/papers/<topic>/paper.typ` into `docs/proofs/<topic>.pdf`, and `test_every_proof_page_embeds_its_paper` fails
   when a page has no iframe. Add the page to the nav in `zensical.toml`.
6. Run `prek run --all-files`, then `cd proofs && lake build`, then compile the paper
   (`typst compile --root papers papers/<topic>/paper.typ`).
7. Look at the compiled PDF. A successful compile does not show a layout error, such as a long code name that runs into
   the next column of a table. Render each page to an image (`pdftoppm -r 75 -png <paper>.pdf <prefix>`), put two pages
   side by side if you wish, and read each image with the image viewer. Check each page for text that overlaps or leaves
   its column, a table row that a page break splits, a line that is stretched by a long unbreakable word, and a formula
   that is cut off. Fix the cause in `proofs/papers/style.typ` when it applies to every paper, and render the pages
   again. Do this check after every change of the paper, and after a change of the style.

## Keep the proof true

- When you change code that a paper covers, read its correspondence table. Update the model, the Lean files and the
  commit in the appendix, and rebuild. A proof of old code is not a proof of the new code.
- Do not mark a proof as checked without a successful `lake build`. If the network blocks elan or the Mathlib cache,
  read the environment documentation, report the blocked host, and say what you ran instead.
- `#print axioms` can be fooled, so CI also replays each proof in the other kernels of Lean
  (`scripts/verification/lean_kernels.py`, `proofs/README.md`). Do not weaken that check, and do not remove its negative
  test `proofs/checks/KernelBypass.lean`: a check that accepts a false theorem shows nothing.
- `proofs/statements.lock` holds what the main theorems say. If it fails, a statement or a definition under it has
  another meaning. Name each changed line to the user, say what it means for the claim, and write the lock with
  `--update-lock` only after the user approves. A new theorem only adds lines, and needs no approval. The line
  `library` changes with the pin of Lean, Mathlib or Aeneas.
- A theorem with many hypotheses needs a witness: a theorem that applies it to one small input
  (`EBaMlProofs/Kernels/Witnesses.lean`). Hypotheses that contradict each other make a theorem true and empty, and no
  kernel reports it.
- `.github/workflows/proofs.yml` runs these checks on each pull request that changes the Lean files, the pins or the
  scripts of the checks. The ruleset of `main` requires them, and a skipped job counts as a pass. A change to the code does not start it, because the proofs do not import the code. The unit tests guard the
  link between the code and the model. The docs build compiles the papers.
- Write the paper by `writing-style.md`: Bourbaki structure, Lamport steps, ASD-STE100 language, one term for one
  concept.
