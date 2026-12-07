# Plan: verified float kernels in Rust, proved in Lean (0.18.0)

You are a senior engineer who writes Lean 4 proofs, floating-point error analysis and Rust extensions for Python
packages. You will implement one milestone of `ROADMAP.md` in the EBaMl repository, one kernel or one small group of
kernels per pull request. Read `CLAUDE.md` and every file in `.claude/rules/` first. Take special care with
`proofs.md`, `semantic-contracts.md`, `architecture.md`, `types.md` and `changelog-and-versioning.md`, because the
project's hooks enforce those rules and `prek run --all-files` must pass before you finish.

<goal>
Every algorithm of EBaMl that a Lean theorem covers runs as compiled Rust code, and the Python version of each
algorithm is deleted. Today each proof describes a model of the Python code over the real numbers, and a unit test
guards the link (contract 1 of `semantic-contracts.md`). After this milestone the theorems are about the function that
runs:

1. Each algorithm is written once in Lean, generic over its number type (`proofs/kernels`). This is the
   specification.
2. The instance at `ℝ` meets the hypotheses of the existing theorems, so those theorems hold for it.
3. The instance at `Float` is linked to the instance at `ℝ` by a float refinement theorem. A value gets an error
   bound. A discrete answer (a set of features, a count, a flag) gets a gap condition: when every number that the
   algorithm compares is far enough from the boundary, the `Float` run takes the same branches as the `ℝ` run.
4. The code that ships is a Rust function in `rust/kernels`. Charon and Aeneas translate it to Lean, and a refinement
   theorem `<kernel>_spec` proves that the translation does not fail and returns the value of the `Float` instance.
   So the theorems of steps 2 and 3 hold for the Rust code.
5. The kernel reports whether the gap condition held. A result that fails it never claims the guarantee of the proof.

The gain in speed is small. The value of the milestone is that the proofs cover the code that runs, including its
floating-point arithmetic.
</goal>

<context>
These facts were true when the plan was written. Check each one again before you act on it.

- K1 (`graphs.bin_groups.group_starts`) is done, and its files are the template for each next kernel:

  | Part | File |
  | --- | --- |
  | Lean specification, generic over the number type, core Lean only | `proofs/kernels/EBaMlKernels/GroupStarts.lean` |
  | Theorems at `ℝ` and the float refinement | `proofs/EBaMlProofs/GraphSimplification/` |
  | Rust kernel, in the subset that Aeneas accepts | `rust/kernels/src/lib.rs` |
  | Lean translation of the Rust kernels (generated, never edited) | `proofs/EBaMlProofs/Kernels/Rust.lean`, written by `proofs/translate.sh` |
  | Refinement theorem `group_starts_spec` and its loop lemmas | `proofs/EBaMlProofs/Kernels/GroupStarts.lean` |
  | Axiom check | `proofs/EBaMlProofs/Kernels/Axioms.lean` |
  | PyO3 function, which reads NumPy arrays | `rust/binding/src/lib.rs` |
  | Type stub of the compiled module | `src/ebaml/core/_kernels.pyi` |
  | Python wrapper, the one way to call a kernel | `src/ebaml/core/kernels.py` |
  | Contract test of the crossings (`CALLED`) | `tests/contract/test_kernel_translation.py` |
  | Paper: Theorem 9 and Corollary 1 | `proofs/papers/graph-simplification/paper.typ` |

- `proofs/` is one Lake project with Lean and Mathlib pinned to `v4.35.0`. It vendors the Aeneas Lean library of
  the fork `michaeljancsy/aeneas` at the commit in `proofs/vendor/aeneas/COMMIT` (`proofs/vendor/aeneas/README.md`).
  Upstream Aeneas has no float model. The fork maps Rust `f64` to Lean `Float` and pins the same Lean and Mathlib as
  `proofs/`. The job `rust translation` checks that the vendored files are the files of the fork at that commit.
- `proofs/translate.sh` runs Charon on `rust/kernels` and Aeneas with `-loops-to-rec` on the result. The job
  `rust translation` of `.github/workflows/proofs.yml` builds both with Nix, runs the script, and fails if `Rust.lean`
  differs from the committed file. To run it locally, build Charon at the commit of the fork's `charon-pin`, and the
  fork with OCaml 5.3 (`opam install ./src --deps-only`, then `make build-dev`).
- The translation puts each Rust operation that can fail (an index out of bounds, an integer overflow, a failed
  `Vec::push`) in the monad `Result`. A refinement theorem that proves `ok` therefore also proves that the Rust code
  does not panic and does not overflow. The proofs use the Aeneas tactics `step`, `scalar_tac` and `scalar_decr_tac`,
  the attribute `@[step]` on each loop lemma, and `termination_by` for each loop.
- Aeneas accepts `while` loops, slices, `Vec`, scalar arithmetic and simple control flow. It rejects some forms, for
  example a `return` inside nested loops, and it does not translate the sort methods of the standard library. Write
  each kernel with `while` loops over indices and plain functions, and check that `translate.sh` accepts it before you
  write a proof.
- `proofs/vendor/lean-ieee754/` proves that the `Float` subtraction rounds to nearest (`float_sub_equiv`), and
  `GraphSimplification/FloatOrder.lean` proves that the order of `Float` is the order of the real numbers. The bridge
  also proves `+`, `*` and sums. It has no theorem for `/`, `abs`, `min` or `max`. Core defines them through
  `Float.toModel`, so they can be proved on the same model.
- rustc does not contract `a * b + c` into a fused multiply-add and does not reorder float operations, so the Rust code
  rounds as the Lean `Float` model does. Do not call `mul_add` or a fast-math intrinsic in a kernel.
- maturin builds the package from `rust/binding` (`[tool.maturin]` in `pyproject.toml`). The module is
  `ebaml.core._kernels`, with the `abi3-py312` feature of PyO3. `wheels.yml` builds the wheels with cibuildwheel and runs
  the unit suite on each one.
- The Python code computes in IEEE 754 doubles with numpy and the built-in `sum`. The values cross into the LLM
  prompts and the MCP tools, and the result types carry a `MinimalityStatus` (`src/ebaml/local/minimality.py`).
- `proofs/EBaMlProofs/LocalExplanations/Covering.lean` proves Theorem 5 (`exact_minimum`, `card_search_space`) about
  `ExactOrMinimal`, and `minimum_of_card_le_one` about the flag `minimum` of `Minimal`. Neither name exists in
  `src/`. Only `CHANGELOG.md` names them.
</context>

<decisions>
The user fixed these points. Ask the user before you change one.

- The kernels are Rust functions with Lean proofs through Charon and Aeneas. The Lean kernels in `proofs/kernels` are
  the specification, and they are not compiled into the package.
- The binding is PyO3, built by maturin into one `abi3` module. Each kernel gets one `#[pyfunction]` in
  `rust/binding`, and Python calls it only through `ebaml.core.kernels`.
- The migration is complete. Each covered Python function calls its kernel, and its Python arithmetic is deleted. No
  environment variable selects a Python fallback. The independent oracles in the tests (the exhaustive search of
  `tests/unit/ebaml/local/conftest.py`) stay, because they check the kernels from outside.
- The kernels run on `f64` (IEEE 754 doubles), the standard of machine learning. Do not replace them with exact
  rational arithmetic.
- Each kernel has a generic Lean definition, theorems at `ℝ`, a float refinement theorem from `Float` to `ℝ`, and a
  refinement theorem from the Rust translation to the `Float` instance.
- **Where the extension ships.** Platform wheels of `ebaml` itself, with the `abi3` tag (`cp312-abi3-<platform>`),
  and an sdist whose build needs a Rust toolchain.
- **Which platforms.** Linux x86-64 and arm64 (glibc), macOS arm64 and x86-64, and Windows x86-64, each a job of
  `wheels.yml`. The package claims only the platforms that the matrix passes. The Linux arm64 job fails its tests
  because OR-Tools, a dependency, has no wheel for that platform. That question is open with the user, and it is not a
  kernel problem.
- **The status of a result that fails the gap condition.** A new `MinimalityStatus` member `FLOAT_NEAR_TIE`. The
  result stays the kernel's answer, but it claims no minimality. The change of contract is approved, and it needs a
  **BREAKING:** fragment.
- **Theorem 5 and `minimum_of_card_le_one`.** Move them into a section "Results with no code" of the paper. Write no
  kernel for them.
</decisions>

<risks>
1. **The fork of Aeneas.** The float model lives in an unmerged fork. `proofs/vendor/aeneas` holds its Lean files at
   one commit, so the proofs build without the fork. The translation still needs the Aeneas program of that commit.
   If upstream Aeneas takes a different float design, the translation and the refinement proofs must follow it.
2. **The sorts.** K3 and K4 sort features by a key. Aeneas does not translate `sort_by`, so write a stable sort in
   the subset (an insertion sort or a merge sort over indices) and prove that it returns `List.mergeSort` of the
   specification. Two stable sorts by the same key give the same list, so prove that your sort is stable and sorted,
   and use the uniqueness lemma of Mathlib. Prove this once, in a file of its own, before K3.
3. **The size of the proofs.** `group_starts_spec` with its loop lemmas has about 100 lines. The gap conditions of
   K3 to K10 are proved on the Lean side, at `Float` against `ℝ`, so the refinement proof of each kernel only follows
   its loops. If a proof grows past about 400 lines, stop and report to the user.
4. **Mutation testing.** cosmic-ray cannot mutate Rust or Lean. The proofs cover the logic of the kernels, and the
   mutation run covers the Python wrappers.
</risks>

<kernels>
The table lists every function in `src/` that a theorem covers and that no blocker stops. Each row is one kernel: one
generic Lean definition, one Rust function, one refinement theorem `<kernel>_spec`, and one Python wrapper that
replaces the function. The names of the theorems are the Lean names. K1 is on `main`: follow its files as the
template.

| Kernel | Python function it replaces | Theorems at `ℝ` | Float refinement |
| --- | --- | --- | --- |
| K1 groups of bins | `graphs.bin_groups.group_starts` | New topic `GraphSimplification`: partition, closeness, greedy rule, uniqueness (from the earlier 0.18.0 plan) | The structure theorems hold for every `close`, so they hold for the `Float` comparison as it is. Closeness at `ℝ` needs a bound: `fl(a - b) ≤ t` gives `a - b ≤ t·(1 + u)`, and the threshold `(max - min)·share` is itself rounded. |
| K2 robust scores | `local.fact_features.robust_scores` (internal to K3–K6 after the move) | The definitions `t`, `p`, `g` of `LocalExplanations/Model.lean` | Each score `sign·s ± z·σ` within two roundings. The masks (`plausible`, `reachable`) are Booleans, not `inf`. |
| K3 minimum change | `counterfactuals._counterfactual`, `_flip_alternatives` | Thm 2 (`min_change`, `min_change_none`, `chosen_bin_differs`, the `On` forms), Recourse Thm 4 (`sorting_cheapest`) | A gap condition on each tested prefix: `\|margin − S_j\| > γ·Σ\|drop\|` for `j = k − 1` and `j = k`. With it, the `Float` k is the minimum of the `ℝ` model. |
| K4 sufficient reason | `sufficient_reasons.fixing_order`, `_sufficient_reason` | Thm 3 (`min_sufficient_reason`, `…_none`), Thm 1 (`threshold_minimal`) | The same gap condition on the guaranteed margins. |
| K5 several margins | `counterfactuals._smallest_counterfactual` (the choice of the margin), `decisions.Margin.value`, `limit`, `offset`, `Threshold.side`, `Interval.side` | Thm 6 (`canFlipInside_iff`, `min_change_inside*`, `shift_*`), Thm 7 (`canFlipClass_iff`, `min_change_class*`, `winner_iff`) | The minimum over margins of K3 answers, first on a tie. Ties in k are integers, so they are exact once each K3 answer is certified. |
| K6 gain tables | `sufficient_reasons.gain_table`, `counterfactuals._alternatives`, the `worst` of `_target_counterfactual`, the score and deviation views of `Feature.against` | `problemOfModels_sufficient`, `sufficient_class_iff`, `sd_sum_bound`, `margin_cfProblem`, `margin_targetProblem` | An error bound on each worst case and each gain. `sd_sum_bound` needs a rounded form, because the sum of two deviations is rounded. |
| K7 sufficiency check | `covering_problem.CoveringProblem.margins`, `sufficient`, `cost` | `Covering.Sufficient`, Recourse `Valid` (`valid_cfProblem_iff`, `valid_targetProblem_iff`, `reaches_of_valid`) | The check is exact on floats for the sum in its order. Its agreement with `ℝ` needs a gap condition on each margin. Keep the sum in the order of the choices, as the docstring of `margins` promises. |
| K8 removal pass | The final loop of `covering_greedy.greedy_cover` (as a separate function `prune` that `greedy_cover` calls) | Thm 4 (`prune_minimal`, `sufficient_mono`) | Minimality holds exactly for the check of K7. It holds at `ℝ` when every check is certified. |
| K9 reduction | `covering_problem.reduce_problem`, `_dominates` | Cor 6 (`exists_plan_iff_kept`, `smallest_plan_iff_kept`), Lemmas 15–16 (`valid_erase`, `valid_swap`, `exists_kept`) | Comparisons of two gains need a gap condition. If a gain is within the gap of zero, or two gains are within the gap of each other, the reduction keeps the alternative. Keeping more alternatives is always safe. |
| K10 bounds and status | `covering_problem.make_cover`, `make_weighted_cover`, `counterfactuals._cost_lower_bound` | Lemma 17 (`card_mul_le_cost`, `cost_lower_bound`, `one_le_card`) | One multiplication. The LP value enters as a hypothesis, as in the paper. |
| K11 MIP encoding and decoding | `covering_backend.build_model` (the matrix, the scaling and `_coefficient`), the decoding of a solution into choices | Recourse Thm 1 and Cor 1 (`ofPlan_feasible_iff`, `toPlan_valid`, `objective_*`, `cheapest_of_optimum`), plus two new lemmas: division by a positive scale keeps the feasible set, and zeroing coefficients below `_NOISE` moves each margin by at most `_NOISE·n`, which is below `MARGIN_EPSILON` | The decoded plan is checked with K7. A plan that K7 rejects is never returned, whatever the solver said. |
| K12 diverse plans | `counterfactuals._exclude` (the reachable masks after each plan) | Recourse Thm 3(b) (`valid_excludeUsed_new`, `cost_mono_excludeUsed`), `valid_of_limits_le` | Exact: masks are Booleans. `cost_mono_excludeUsed` keeps the optimality of the solver as a hypothesis. |
| K13 centring of multiclass graphs | The centring in `graphs.ebm_graph` (`scores - scores.mean(axis=1, keepdims=True)`) | MulticlassScores Thm 4(b) (`graph_mean`, `graph_sub`) | A bound on each difference of two classes. It needs division in the bridge. |

Do the kernels in this order: K2–K5, then K6–K10, then K11–K13. Write K12. The theorem of K12 holds for the masks,
but only the Aeneas translation links the code that builds the masks to that theorem, so the user keeps the kernel.
One question is open with the user. Ask it again before the pull request of the kernel, and do not start K11 or K13
without an answer:

- Keep K11 and K13 at `ℝ`? K11 builds the matrix of a solver whose answer K7 checks anyway, and K13 needs division
  in the float bridge. The proposal is to name both in the limits of the papers, and to write no kernel for them.

These parts stay out of scope. Name each one in the limits of the papers and in the docs page:

- `graphs.model_kinds.MulticlassClassifier.predict` (softmax) and `predict_graph`: IEEE 754 does not require `exp` to
  be correctly rounded, so the result depends on the libm of the platform. MulticlassScores Thm 1–3 and 4(c) stay at
  `ℝ`.
- The MIP and LP solvers (OR-Tools, HiGHS, GLOP, SCIP, CP-SAT) and the LP value of `covering_solvers._lower_bound`.
  The kernels check what the solvers return (K7, K11) but cannot prove what the solvers did.
- The greedy picks of `greedy_cover` and the moves of `LocalSearchCover`: no theorem covers them. Only their removal
  pass (K8) and their check (K7) move.
- `completions.py` (sampled estimates), the cost strategies of `costs.py`, and `RecourseOptions.restrict` with
  `ValueRange` and `Levels`: no theorem covers them.
- The arithmetic of the result types in Python, for example the new scores of `after` in `_smallest_counterfactual`
  and the `delta` of each `Change`. Move a number into a kernel when a prompt claims a property of it. Otherwise
  keep it, and list it in the limits.
- The hardness theorems (Thm 8 and Thm 10, Recourse Thm 8): they are about the problems, not about a function.
</kernels>
<steps>
For each kernel of the table, in one pull request or a stack of small ones:

1. **Write the specification.** Add the generic definition and its `Float` instance to `proofs/kernels/EBaMlKernels/`,
   with core Lean only. Give it the order of operations of the Python code, and write that order in its docstring.
2. **Prove the theorems at `ℝ`.** Prove that the `ℝ` instance meets the hypotheses of the theorems in the table. Do
   not weaken a theorem to fit the code (contract 1).
3. **Prove the float refinement.** Prove the gap condition or the error bound of the table, from the `Float` instance
   to the `ℝ` instance. Add each new bridge theorem (division, `abs`, `min`, `max`) next to the ones of
   `FloatOrder.lean`, with the three standard axioms only.
4. **Write the Rust kernel.** Add a `pub fn` to `rust/kernels/src/lib.rs` (or a module of the crate when the file
   grows). It reads slices of `f64` and `usize` and returns its result with the gap flag. It allocates no memory that
   it can size before the loop, and it has a Rust unit test. Run `proofs/translate.sh` and commit `Rust.lean`.
5. **Prove the refinement of the translation.** Add `proofs/EBaMlProofs/Kernels/<Kernel>.lean` with one `@[step]`
   lemma for each loop and the theorem `<kernel>_spec`: under the size hypotheses that the binding guarantees, the
   translation returns `ok` with the value of the `Float` instance. Add a corollary that applies the theorems of
   steps 2 and 3 to the Rust code, as `rust_float_groups` does. Add both to `Kernels/Axioms.lean`, and import the file
   in `proofs/EBaMlProofs.lean`. Run `cd proofs && lake build`.
6. **Expose the kernel to Python.** Add a `#[pyfunction]` to `rust/binding/src/lib.rs` that reads NumPy arrays
   (`as_standard_layout` for any order of the array), checks the sizes that `<kernel>_spec` assumes, and calls the
   kernel. Add its stub to `_kernels.pyi`, its wrapper to `ebaml.core.kernels`, and its name to `CALLED` of
   `tests/contract/test_kernel_translation.py`. The wrapper returns Python values or an attrs class (`types.md`).
7. **Check against the Python function.** Run a differential check before you delete the Python function, so that you
   know what changed. The check is a throwaway script in your scratch directory. Do not commit it: once the Python
   function is gone, it has nothing to compare against, and the committed tests of step 9 guard the kernel.
   1. Copy the old Python function from the base branch into the scratch directory (`git show <base>:<path>`), and
      load it by path, so that the script calls the old code and the new kernel in one process.
   2. Draw the inputs from a random generator with a fixed seed, and write the seed in the report. Cover random EBMs
      of every kind, the fixtures of the unit suite, ties, equal and nearly equal values (`1e-16`, `5e-324` apart),
      tiny and huge scales (`1e-300` to `1e300`), NaN, infinities, signed zeros, a threshold or margin of exactly 0, of
      infinity and of exactly one compared value, and inputs at the gap. Run at least 100,000 cases.
   3. Compare every field of the results of the old function and of the kernel. Count the differences by class (for
      example "NaN, several classes" or "finite, within the gap").
   4. Compare the kernel with a second oracle: the rule of the docstring or the paper, written plainly in the script.
      This comparison must give no difference outside the gap. It shows that each difference of the first comparison
      is a change that the PR intends, and not a new error.
   5. Expect bit equality where the kernel keeps the order of operations of the Python code. A difference is
      acceptable only when the kernel flags the input as within the gap, or when it is a bug of the Python code that
      the PR fixes. A fix needs a guard test that fails on the old code and a `Fixed` changelog entry.
   6. Report a table in the section "Tests and guards" of the PR: for each comparison, the number of cases, the number
      of differences, their classes and the reason for each class. Name the seed and the input mix.

   The check of K1 in #208 is the reference: 198,555 cases. Against the old Python function it gave 2,160
   differences, all a NaN in a later class of a graph with several classes, which the old `max` let join a group (a
   bug that the PR fixes). Against the rule of the docstring it gave none.
8. **Replace the Python code.** Replace the body of the Python function with a call to its wrapper. Keep the public
   signatures, the attrs result types and the docstrings, and point each docstring to the paper in one sentence.
   Validate the inputs at the edge (finite scores and deviations, shapes, `z ≥ 0`), and raise the errors of
   `ebaml.core.exceptions`. Turn a failed gap into the status of decision 8. Delete the Python arithmetic that the
   kernel replaced, and search for its old helpers (`rg -n "<name>"`).
9. **Test the kernel.** Pick the suite by the question (`testing.md`):
   - Unit: the existing tests of each module run unchanged against the kernel. Add one test for the gap flag: an input
     built to sit within the gap of a tie gets the near-tie status. Add the tests of `test_kernels.py` for the new
     wrapper: an empty input, an array that is not contiguous, and calls from many threads.
   - Oracles: a committed hypothesis test compares each kernel with the independent oracles of
     `tests/unit/ebaml/local/conftest.py` on small models, and with a NumPy reference written in the test for the
     values (K2, K6). Assert the error bound of the refinement theorem, not bit equality, for the values.
   - Contract: `test_kernel_translation.py` must pass with the new row of `CALLED`.
   - Semantic contracts: the guards of `semantic-contracts.md` must pass unchanged. A change to a guard or to an oracle
     needs the user's approval.
10. **Write the paper.** Add a section "Floating-point refinement" to the paper of the topic of the kernel. For each
    kernel give: the generic definition, the instance at `ℝ` and the theorem that it meets, the rounding model and the
    bridge theorems that it uses, the gap condition or the error bound with its constants, the refinement theorem of
    the Rust code, and the table from each symbol to the Lean name, the Rust function and the Python wrapper. The
    limits name the translation (Charon, the fork of Aeneas), rustc, PyO3, the bridge (its review status included)
    and the out-of-scope parts of `<kernels>`. Section 6 of `proofs/papers/graph-simplification/paper.typ` is the
    template. Follow every step of `proofs.md`, including the rendering check of each page, and update the proof page
    in `docs/`.
11. **Measure.** Run `uv run python benchmark/run.py performance` on the branch and on `main`, and compare them with
    `benchmark/run.py performance compare`. Report a kernel that is slower than the code that it replaced to the user
    before you ship it.
</steps>

<release>
Each kernel pull request that changes behaviour or the public API gets a changelog fragment. The first pull request
that uses the status of decision 8 marks it **BREAKING:**. The pull request that completes the table sets
`version = "0.18.0"` in `pyproject.toml`, runs `uv lock`, adds `docs/float-kernels.md` (what the kernels are, what is
proved and what is not, which platforms have wheels, and what the near-tie status means for a reader of an
explanation), and marks the 0.18.0 row of `ROADMAP.md` as done. Delete this plan in that pull request, unless a later
milestone uses it.
</release>

<done>
- Each function in `<kernels>` calls its kernel, and none of its Python arithmetic is left. `rg` finds no fallback.
- The uncommitted differential check of step 7, with both comparisons, ran for each kernel. Each pull request reports
  the table of step 7.6 and explains every difference.
- For each kernel, the `ℝ` instance meets the existing theorems, a float refinement theorem links the `Float` instance
  to it, and `<kernel>_spec` links the Rust translation to the `Float` instance. `lake build` passes, every
  `#print axioms` lists only `propext`, `Classical.choice` and `Quot.sound`, and the job `rust translation` passes.
- A result whose gap condition failed reports the status of decision 8, and a unit test shows it for each sorting
  kernel.
- The papers name every out-of-scope part, and their pages render without layout errors.
- The wheels install and pass the unit suite on every platform of decision 7, and the sdist builds with a Rust
  toolchain.
- `tests/api/public_api.json` changes only by the names that the user approved.
- `prek run --all-files`, `uv run pytest`, the mutation run of the changed Python lines, `cd proofs && lake build`
  and the strict docs build pass.
</done>
