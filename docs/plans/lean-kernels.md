# Plan: verified float kernels in Lean (0.18.0)

You are a senior engineer who writes Lean 4 proofs, floating-point error analysis and native extensions for Python
packages. You will implement one milestone of `ROADMAP.md` in the EBaMl repository. Read `CLAUDE.md` and every file in
`.claude/rules/` first. Take special care with `proofs.md`, `semantic-contracts.md`, `architecture.md`, `types.md` and
`changelog-and-versioning.md`, because the project's hooks enforce those rules and `prek run --all-files` must pass
before you finish.

<goal>
Every algorithm of EBaMl that a Lean theorem covers runs as compiled Lean code. Python calls that code through a cffi
extension in API mode, and the Python version of each algorithm is deleted. Today each proof describes a model of the
Python code over the real numbers, and a unit test guards the link (contract 1 of `semantic-contracts.md`). After this
milestone the theorems are about the function that runs:

1. Each algorithm is written once in Lean, generic over its number type.
2. The instance at `ℝ` meets the hypotheses of the existing theorems, so those theorems hold for it.
3. The instance at `Float` is the code that ships. A refinement theorem links it to the instance at `ℝ`. A value gets
   an error bound. A discrete answer (a set of features, a count, a flag) gets a gap condition: when every number that
   the algorithm compares is far enough from the boundary, the `Float` run takes the same branches as the `ℝ` run.
4. The kernel reports whether the gap condition held. A result that fails it never claims the guarantee of the proof.

The gain in speed is small. The value of the milestone is that the proofs cover the code that runs, including its
floating-point arithmetic.
</goal>

<context>
These facts were true when the plan was written. Check each one again before you act on it. The facts that nobody has
tested yet are marked "check in phase 0".

- `proofs/` is one Lake project with Lean and Mathlib pinned to `v4.35.0`. It has three topics, `LocalExplanations`,
  `MulticlassScores` and `Recourse`, with 98 main theorems listed in the three `Axioms.lean` files. The models are
  `noncomputable` definitions over `ℝ`, and the theorems state "the first k with ..." through hypotheses, not
  through a function.
- A computable map from `ℝ` to `Float` cannot exist, because rounding a real number needs comparisons that are not
  decidable. So the definitions cannot become computable by a coercion at their inputs and outputs. The route is a
  definition generic over `α` with only the operations that it uses (`Add`, `Sub`, `Mul`, `Div`, `Neg`, `LT`, `LE`,
  `DecidableRel`, `OfScientific`). Core `Float` has all of them, and so does `ℝ` through Mathlib. The `ℝ` instance of
  `DecidableRel` is classical. That is acceptable, because the `ℝ` instance only appears in proofs and never runs.
- The theorems do not transfer to `Float` directly. `Float` is not an ordered field: its addition is not associative,
  NaN breaks the total order, and it has two zeros. The refinement theorems close this gap.
- Core `Float` operations are `@[extern]` functions with no lemmas in core or Mathlib.
  [lean-ieee754](https://github.com/girving/lean-ieee754) (Apache-2.0) proves, with only the three standard axioms,
  that Lean's `Float` multiplication and addition equal the rounded real operations for finite operands with no
  overflow. Its theorems are `float_add_equiv`, `float_mul_equiv` and `floatDot_equiv`. It has summation and
  dot-product error bounds based on `γ₂ₙ`. It pins Lean 4.33.1. It is young (a few commits), was written mostly by
  language models, and has had no independent expert review. It covers the logical model of `Float`, not the C code
  that Lean generates. Check in phase 0: whether it builds on `v4.35.0` with the Mathlib pin of `proofs/`, and whether
  it covers subtraction, division, negation, `abs`, `min`, `max` and the order `<` and `≤`.
  [flean](https://github.com/MinusGix/flean) (MIT or Apache-2.0, sorry-free) is the fallback for the rounding theory,
  but it has no bridge to Lean's `Float`.
- The Python code computes in IEEE 754 doubles with numpy and the built-in `sum`. The values cross into the LLM
  prompts and the MCP tools, and the result types carry a `MinimalityStatus` (`src/ebaml/local/minimality.py`).
- The package is pure Python: `uv_build` builds one `py3-none-any` wheel that ships the generated `baml_sdk`. CI runs on
  `ubuntu-latest` only, with Python 3.12 to 3.15.
- cffi in API mode compiles a CPython extension module from a C source and a `cdef`. It releases the GIL during each
  call. With `py_limited_api` it builds an `abi3` wheel that serves every CPython from 3.12. A free-threaded CPython
  cannot load an `abi3` module. Check in phase 0: a cffi wheel for Python 3.15, and the `abi3` build on each platform.
- A C caller of a Lean library starts the runtime once (`lean_initialize_runtime_module`, the `initialize_<Module>`
  function of the library, then `lean_io_mark_end_initialization`). A thread that the runtime did not start calls
  `lean_initialize_thread` before it touches a Lean object. `describe_ebm` and the MCP server call from several
  threads. Check in phase 0: the exact names and calls for `v4.35.0`, and the static libraries that the runtime needs
  (`libleanrt`, `libInit`, GMP, libuv).
- Clang contracts `a * b + c` into a fused multiply-add by default (`-ffp-contract=on`), which rounds differently from
  the model. The generated C must be compiled with `-ffp-contract=off`.
- `proofs/EBaMlProofs/LocalExplanations/Covering.lean` proves Theorem 5 (`exact_minimum`, `card_search_space`) about
  `ExactOrMinimal`, and `minimum_of_card_le_one` about the flag `minimum` of `Minimal`. Neither name exists in
  `src/` any longer. Only `CHANGELOG.md` still names them.
</context>

<decisions>
The user fixed these points. Ask the user before you change one.

- The binding is cffi in API mode, not ctypes.
- The migration is complete. Each covered Python function calls its kernel, and its Python arithmetic is deleted. No
  environment variable selects a Python fallback. The independent oracles in the tests (the exhaustive search of
  `tests/unit/ebaml/local/conftest.py`) stay, because they check the kernels from outside.
- The kernels run on `Float` (IEEE 754 doubles), the standard of machine learning. Do not replace them with exact
  rational arithmetic.
- Each kernel has a generic definition, theorems at `ℝ`, and a refinement theorem from `Float` to `ℝ`.
- This plan replaces the earlier plan of 0.18.0, which shipped one kernel (`group_starts`) through ctypes in an
  optional extra with a Python fallback. `group_starts` is kernel K1 below.

- **Where the extension ships.** Platform wheels of `ebaml` itself, with the `abi3` tag (`cp312-abi3-<platform>`),
  and an sdist whose build needs elan and a C and C++ compiler. The build backend changes from `uv_build` to
  scikit-build-core with a small CMake file.
- **Which platforms.** Linux x86-64 and arm64 (manylinux_2_28), macOS arm64 and x86-64, and Windows x86-64, each a
  `cibuildwheel` job. The package claims only the platforms that the matrix passes.
- **The Lean runtime.** The official `libleanrt.a` has local-exec thread-local storage, so it cannot link into a
  shared object. The build compiles the runtime sources of the pinned Lean tag again with `-fPIC` and
  `-ftls-model=initial-exec`, the flags of Lean's own target `leanrt_initial-exec`. This second build is approved.
- **The status of a result that fails the gap condition.** A new `MinimalityStatus` member `FLOAT_NEAR_TIE`. The
  result stays the kernel's answer, but it claims no minimality. The change of contract is approved, and it needs a
  **BREAKING:** fragment.
- **Theorem 5 and `minimum_of_card_le_one`.** Move them into a section "Results with no code" of the paper. Write no
  kernel for them.

</decisions>

<phase0>
Measured on Linux x86-64 with Lean `v4.35.0`, GCC and CPython 3.13. Measure the other platforms in CI.

- `libleanrt.a` of the official toolchain has 307 `R_X86_64_TPOFF32` relocations (local-exec TLS). A shared object
  that links it does not build. The toolchain ships no runtime sources and no `libleanrt_initial-exec.a`.
  `libleanshared.so` uses initial-exec TLS, but it is 161 MB stripped.
- The runtime sources of the tag `v4.35.0` (`src/runtime`, the list `RUNTIME_OBJS` of its `CMakeLists.txt`, and
  `mimalloc.cpp` with mimalloc `v3.4.5`) compile with `g++ -std=c++20 -O3 -fPIC -ftls-model=initial-exec
  -ffp-contract=off -DLEAN_MULTI_THREAD -DLEAN_MMAP -DLEAN_EXPORTING`, the headers of libuv `v1.48.0` and the
  installed `include/` of the toolchain, without GMP. The build takes about one minute. The toolchain's `libuv.a`,
  `libgmp.a`, `libssl.a` and `libcrypto.a` have no non-PIC relocations.
- Lake writes the C of each kernel module (facet `c`). CMake compiles it with `-ffp-contract=off -fPIC` and the
  compiler of the runtime, because the clang of the Lean toolchain needs glibc 2.29, which manylinux_2_28 lacks.
- The cffi extension (`abi3`) links the Lean library, `libInit.a`, the PIC runtime, `libuv.a` and a static
  libstdc++. It is 3.9 MB, it needs only `libc`, `libm` and `libgcc_s`, and it has 224 bytes of static TLS.
- Import 1.6 ms, runtime start 3.6 ms. `group_starts` on 100 features of 64 bins: 1.1 ms through cffi and NumPy,
  0.9 ms in Python. Calls from 16 threads, each started with `lean_initialize_thread`, give correct results.
- A differential run of 20000 random inputs found differences only for NaN scores in graphs with several columns.
  The Python code uses the built-in `max`, which keeps a NaN only in the first column, so a NaN in a later column does
  not open a group. Its comment says that a NaN opens a group. K1 makes every NaN open a group, and its pull request
  names the fix.
- The Mathlib cache of `proofs/` downloads. lean-ieee754 (commit `529ed78`) builds on `v4.35.0` with the Mathlib of
  `proofs/` after a change of three lines in `FP/Native/Unpack.lean`. Its native bridge proves `+`, `-`, `*` and
  sums, with the three standard axioms only. It has no native theorem for `/`, `<`, `≤`, `abs`, `min` or `max`. Core
  defines `Float.lt`, `Float.le`, `Float.div` and `Float.neg` through `Float.toModel`, so these theorems can be
  proved on the same model. Vendor the bridge with its notice in `proofs/vendor/`.
</phase0>

<kernels>
The table lists every function in `src/` that a theorem covers and that no blocker stops. Each row is one kernel: one
generic Lean definition, one export, and one Python wrapper that replaces the function. The names of the theorems are
the Lean names.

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
| K13 centring of multiclass graphs | The centring in `graphs.ebm_graph` (`scores - scores.mean(axis=1, keepdims=True)`) | MulticlassScores Thm 4(b) (`graph_mean`, `graph_sub`) | A bound on each difference of two classes. It needs division in the bridge (check in phase 0). |

Do the kernels in this order: K1 (the pilot, which builds the whole route), then K2–K5, then K6–K10, then K11–K13. Ask
the user to drop K12 if its cost is high: it replaces a few lines of mask code, and its theorem holds for the masks as
they are.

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
0. **Check that the route works (a spike).** On a branch, write a Lean library that imports only core Lean, with one
   generic function over `α` and its `Float` instance exported with `@[export ebaml_spike]`. Write a C shim and a cffi
   API-mode build (`ffibuilder.cdef`, `ffibuilder.set_source("ebaml._kernels", ...)` with the static libraries of
   `lake build` and the Lean runtime). Call it from Python on the CI runners of every platform of decision 2. Record:
   - the build time, the size of the extension, and which runtime libraries it links;
   - the time to start the runtime, and the time of one call on 100 features of 64 bins;
   - calls from a pool of threads, with and without `lean_initialize_thread`, under `describe_ebm`;
   - an `abi3` wheel that loads on Python 3.12 and 3.15;
   - whether lean-ieee754 builds on `v4.35.0` with the Mathlib of `proofs/`, and which operations its bridge covers;
   - that the generated C compiles with `-ffp-contract=off` on each compiler, and that a test of `fma`-sensitive
     input gives the same bits as numpy.
   If a platform fails or the bridge does not build, stop and report to the user with the measurements. Do not add a
   new axiom to work around a failure.
1. **Lay out the Lean code.** Add to the Lake project of `proofs/`:
   - a library `EBaMlKernels` that imports only core Lean, never Mathlib, so that the extension stays small and its
     build needs no Mathlib cache. It holds the generic definitions, the `Float` instances, the exports and nothing
     else;
   - a topic `EBaMlProofs/Kernels/` that imports `EBaMlKernels`, Mathlib and the float bridge. For each kernel it
     holds the proof that the `ℝ` instance meets the hypotheses of the existing theorem, and the refinement theorem;
   - the float bridge, as a pinned Lake dependency if it builds on `v4.35.0`, else as vendored files with their
     Apache-2.0 notice in `proofs/vendor/`. Run `#print axioms` on every bridge theorem that you use.
   Write each kernel over arrays with proved bounds (`Fin n`, `Array.size` facts), so that it can never `panic!`, and
   use `List.mergeSort` with its lemmas for the sorts. Give each definition the order of operations that the
   refinement theorem assumes, and write that order in its docstring.
2. **Write the C shim and the binding.** Add `src/ebaml/core/kernels/` (or one module, `src/ebaml/core/lean_kernels.py`,
   if one file is enough):
   - one C file with one function for each export. Each function takes flat `double` and `int32_t` buffers with their
     lengths, copies them into Lean arrays, calls the export, writes the result into buffers that the caller
     allocated, and releases every Lean object. Python never holds a Lean object;
   - the cffi build script and the `cdef` of the shim;
   - a loader that starts the runtime once, under a lock, and starts each new thread before its first call.
   `core` is the lowest layer, so `graphs` and `local` may both import the binding. Register the binding in
   `architecture/abstractions.yml` as the one contract for calling a kernel. Run the semgrep rule of I/O in domain code,
   and ask the user if it fails. Add the module of the extension to the import-linter contracts.
3. **Port one kernel at a time.** For each kernel of the table, in one pull request or a stack of small ones:
   1. Write the generic definition and its `Float` instance.
   2. Prove that the `ℝ` instance meets the hypotheses of the theorems in the table. Do not weaken a theorem to fit the
      code (contract 1).
   3. Prove the refinement theorem, with the gap condition or the error bound in the table.
   4. Make the export return the gap flag with the answer, and turn a failed gap into the status of decision 3.
   5. Run a differential check against the Python function before you delete it, so that you know nothing changed.
      Write a throwaway hypothesis script in your scratch directory, not in `tests/`. It calls the old Python function
      and the new kernel on the same inputs: random EBMs of every kind, the fixtures of the unit suite, ties, equal
      bins, large and tiny scores, and inputs at the gap. Compare every field of the results. Expect bit equality where
      the kernel keeps the order of operations of the Python code. Investigate each difference. A difference is
      acceptable only when the kernel flags the input as within the gap. Report the number of cases and every
      difference in the pull request. Do not commit the script: once the Python function is gone it has nothing to
      compare against, and the oracles of step 4 guard the kernel from then on.
   6. Replace the body of the Python function with a call to its wrapper. Keep the public signatures, the attrs
      result types and the docstrings, and point each docstring to the paper in one sentence. Validate the inputs at
      the edge (finite scores and deviations, shapes, `z ≥ 0`), and raise the errors of `ebaml.core.exceptions`.
   7. Delete the Python arithmetic that the kernel replaced, and search for its old helpers (`rg -n "<name>"`).
4. **Test each kernel.** Pick the suite by the question (`testing.md`):
   - Unit: the existing tests of each module run unchanged against the kernel. Add one test per kernel for the gap
     flag: an input built to sit within the gap of a tie gets the near-tie status.
   - Oracles: a committed hypothesis test compares each kernel with the independent oracles of
     `tests/unit/ebaml/local/conftest.py` on small models, and with a NumPy reference written in the test for the
     values (K2, K6, K13). Assert the error bound of the refinement theorem, not bit equality, for the values.
   - Contract: a test reads the `cdef` and the exported Lean names, and fails when a symbol or a signature differs. Add
     each crossing to a table, as `CALLED` of `test_sdk_calls.py` does for `baml_sdk`.
   - Semantic contracts: the guards of `semantic-contracts.md` must pass unchanged. A change to a guard or to an oracle
     needs the user's approval.
   - Threads: one integration test runs `describe_ebm` with a fake LLM and a pool of threads that call the kernels.
   Mutation testing cannot mutate Lean code. Write in the PR that the proofs cover the Lean side, and keep the
   mutation run on the Python wrappers.
5. **Write the papers.** Add a section "Floating-point refinement" to each of the three papers, and the topic
   `GraphSimplification` with its own paper. For each kernel give: the generic definition, the instance at `ℝ` and the
   theorem that it meets, the rounding model and the bridge theorems that it uses, the gap condition or the error
   bound with its constants, and the table from each symbol to the Lean name and the Python wrapper. The limits name
   the C shim, cffi, the compiler flags, the bridge (its review status included) and the out-of-scope parts of
   `<kernels>`. Follow every step of `proofs.md`, including the rendering check of each page.
6. **Package and release.** Follow decisions 1 and 2:
   - Change the build backend, and keep the generated `baml_sdk` in the wheel.
   - Add a `cibuildwheel` workflow that installs elan, runs `lake build EBaMlKernels`, builds the extension with
     `-ffp-contract=off`, and runs the unit suite on each wheel. Add its jobs to `GATES` of `.github/scripts/ci_report.py`
     and, if they are required, to `.github/rulesets/main.json`.
   - Install elan in every CI job that imports `ebaml`: pytest, the docs, the notebooks and the benchmarks. Add a
     check, like `scripts/release/toolchain_pin.py`, that the elan toolchain of the build equals `proofs/lean-toolchain`.
   - Run `scripts/release/smoke_install.py` on each wheel, and check that the extension loads and K3 returns the
     result of a known model.
   - Update `.github/workflows/release.yml` so that the tag builds and publishes every wheel and the sdist.
   - Update `CLAUDE.md` (the commands and the toolchain line), `docs/setup.md`, `CONTRIBUTING.md` and the README
     requirements: `uv sync` now needs elan.
7. **Measure.** Run `uv run python benchmark/run.py performance` on the branch and on `main`, and compare them with
   `benchmark/run.py performance compare`. Put the table in `benchmark/performance/README.md`. Report a kernel that is
   slower than the code that it replaced to the user before you ship it.
8. **Write the docs.** Add `docs/float-kernels.md`. It says what the kernels are, what is proved and what is not, which
   platforms have wheels, and what the near-tie status means for a reader of an explanation. Add
   `docs/graph-simplification-proof.md` with the parts that `proofs.md` lists, and update the three existing proof
   pages with the refinement. Add the pages to the nav in `zensical.toml`, and add the topic to `proofs/README.md`.
</steps>

<release>
The work comes in several pull requests: the spike (no release), the layout and K1, one stack for each group of
kernels, and the packaging. Each one that changes behaviour or the public API gets a changelog fragment. The new
status of decision 3 is **BREAKING:**. The pull request that ships the platform wheels and completes the table sets
`version = "0.18.0"` in `pyproject.toml`, runs `uv lock`, and marks the 0.18.0 row of `ROADMAP.md` as done. Delete
this plan in that pull request, unless a later milestone uses it.
</release>

<done>
- Each function in `<kernels>` calls its kernel, and none of its Python arithmetic is left. `rg` finds no fallback.
- The uncommitted differential check of step 3.5 ran for each kernel. Each pull request reports the number of cases
  and explains every difference.
- For each kernel, the `ℝ` instance meets the existing theorems, and a refinement theorem links the `Float` instance
  to it. `lake build` passes, and every `#print axioms` lists only `propext`, `Classical.choice` and `Quot.sound`.
- A result whose gap condition failed reports the status of decision 3, and a unit test shows it for each sorting
  kernel.
- The papers name every out-of-scope part, and their pages render without layout errors.
- The wheels of decision 2 install and pass the unit suite on every platform, and the sdist builds with elan.
- `tests/api/public_api.json` changes only by the names that the user approved.
- `prek run --all-files`, `uv run pytest`, the mutation run of the changed Python lines, `cd proofs && lake build`
  and the strict docs build pass.
</done>
