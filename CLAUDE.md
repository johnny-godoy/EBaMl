# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

<project>
EBaMl explains and edits Explainable Boosting Machines in plain words with any LLM. Python
extracts graphs from an EBM (`interpret`). BAML holds the prompts, the LLM clients and the chain-of-thought pipelines.
The default LLM is OpenRouter's `openrouter/free`, which needs `OPENROUTER_API_KEY`.
</project>

<commands>
Requirements: Python 3.12 or later (CI tests 3.12, 3.13, 3.14 and 3.15; the development environment uses `.python-version`), `uv`, the BAML toolchain 0.26 or later, and a Rust toolchain (`cargo`). `uv sync` builds the package with maturin: it compiles the Rust kernels of `rust/kernels` through the PyO3 crate `rust/binding` into the module `ebaml.core._kernels`, which only `ebaml.core.kernels`, `ebaml.core.cover_kernels` and `ebaml.core.model_kernels` import. elan is needed only for the proofs. `baml.toml` pins the toolchain to the `baml-bridge` version that `pyproject.toml` requires, because the wheel ships a generated `baml_sdk` (`scripts/release/toolchain_pin.py`).

Run the development commands as tasks. A task runs a group of commands, keeps going after a failure, and prints one table
with the status and time of each step. It shows the last lines of each failed step, and it writes the whole output of
each step to `target/tasks/<task>-<step>.log`. Read that log when the tail is not enough, and do not run the failed
command again only to see its output. `uv run python -m scripts.dev.tasks list` shows every task with its commands, and
`scripts/dev/tasks.py` is the one source of the commands.

```bash
uv sync
uv run python -m scripts.dev.tasks run check   # the gate before you report a task as done: sdk, baml, lint, unit, suites, docs-examples
uv run python -m scripts.dev.tasks run NAME [--fail-fast]   # one task of the table below; --fail-fast stops at the first failure
```

| Task | Run it when | What it runs |
| --- | --- | --- |
| `sdk` | After every `.baml` change | `baml generate`, `baml fmt`, `baml check`. `src/baml_sdk/` is gitignored and generated. |
| `baml` | After a prompt change | The offline BAML tests (`baml test -x root::Live`) with `OPENROUTER_API_KEY=unused`. |
| `lint` | After any change | `prek run --all-files`: every hook (ruff, pyrefly, semgrep, layout, size, ignores, cargo fmt and clippy, ...). |
| `unit` | After a change of `src/` | `tests/unit` with the 100 % coverage gate. |
| `suites` | After a change that crosses a boundary | Integration, API and contract tests, against a local LLM server. |
| `docs-examples` | After a change of docs or docstrings | The code examples of `README.md`, `docs/`, the agent skill and the docstrings, with fake LLM replies. |
| `check` | Before you report done | `sdk`, `baml`, `lint`, `unit`, `suites` and `docs-examples`. |
| `rust` | After a change of `rust/` | `cargo fmt`, `clippy -D warnings`, `cargo test` and `cargo doc` (the gate `cargo test + doc`). |
| `docs` | After a change of the site | The strict docs build, and the site tests (axe, keyboard, links, HTML, Lighthouse, AEO; needs `npm ci --prefix tests/site`). |
| `verify` | After a change of a `# @` contract or `rust/guards` | Nagini (needs Java) and Verus (needs the pinned `cargo-verus` on `PATH`). |
| `mutation` | Before a pull request | Cosmic-ray on the lines that differ from `origin/main`. CI requires zero survivors. |

Run one test without the coverage gate with `uv run pytest tests/unit/ebaml/test_x.py::test_name --no-cov`. Put
`~/.baml/bin` first on `PATH` (the tasks do it), because older `baml` versions lack `describe`. These commands have no
task:

```bash
baml test -i root::Live            # live prompt tests (baml_src/tests/live/); send real requests, need a real key
uv run python -m scripts.architecture.abstractions --search graph text   # find a shared contract before you add one; --check validates architecture/abstractions.yml
uv run --only-group dist python -m scripts.release.smoke_install dist/ebaml-X.Y.Z-py3-none-any.whl X.Y.Z --extras mcp   # install a built file in a clean environment; the release workflow runs it
uv run python -m scripts.release.api_breaks --base origin/main   # a break of ebaml.__all__ against the newest release needs a MAJOR version
uv run python scripts/mutation/run.py --module src/ebaml/<package>/x.py   # mutation tests of one module
(cd proofs && lake build)          # check the Lean proofs; needs elan, CI runs it when proofs/ changes, see .claude/rules/proofs.md
uv run --only-group lean python -m scripts.verification.lean_kernels   # after lake build: replay the proofs in independent kernels, compare proofs/statements.lock; needs bubblewrap
python3 -m scripts.ci.lean_warnings <log of lake build>   # a warning of a Lean file fails CI, see .claude/rules/lean.md
CHARON=… AENEAS=… proofs/translate.sh   # after a change of rust/kernels: write proofs/EBaMlProofs/Kernels/Rust.lean; CI checks it
uv run python scripts/llm/openrouter.py   # optional live test; sends real requests
uv run python benchmark/run.py accuracy --task monotonicity --limit 10 --output results.json   # sends real requests
uv run python benchmark/run.py performance --output perf.json   # time the work around the LLM; a local fake LLM, no real request
uv run --group docs python -m scripts.docs.build serve   # preview the docs; the first run exports the notebooks and is slow
```

CI installs the BAML toolchain of the `baml-bridge` version in `uv.lock` (`scripts/release/baml_toolchain.py`), because a newer toolchain writes a `baml_sdk` that the locked `baml-bridge` cannot read. `ebaml.llm.sdk_setup.ensure_sdk` runs when `llm/drivers.py` loads, not on `import ebaml`. If `EBAML_AUTO_GENERATE_SDK=on`, it runs `baml generate` when `baml_sdk` is missing and repairs a toolchain version skew. Otherwise it raises `SDKUnavailableError` with the fix steps. Set that variable in the development environment. `ebaml.core.settings` reads every `EBAML_*` variable (`docs/environment-variables.md`). `ebaml.llm.provider_errors` turns the provider errors that a user can fix (missing or rejected key, rate limit, no connection) into `LLMRequestError` subclasses with fix steps. CI runs prek and the secret scans first, then
`baml` and pytest, then, in pull requests, mutation testing of the changed lines. A weekly workflow runs all modules, one job each, when code changed that week. A second weekly workflow runs trivy on the lockfile and opens an issue for a fixable HIGH or CRITICAL CVE.
</commands>

<architecture>
The boundary between the two languages is the generated `baml_sdk` package.

- `baml_src/talk_to_ebm.baml` holds the prompts, the default LLM clients, the three-turn graph description chain, the
  summary, `describe_ebm` and the token accounting. The clients are `RouterBase`, `RouterLongBase` and
  `RouterBenchmarkBase`. `ai.clients.Retry` wraps each one (`Router`, `RouterLong`, `RouterBenchmark`). The `*Base`
  lines set the default model only. To change it, edit them, keep `short_defaults`, `long_defaults` and
  `benchmark_defaults` in `model_spec.baml` equal to their settings, and run `baml generate`.
- Users choose the model with `model=` (`ModelOptions` in `llm/options.py`). `ModelSpec` in `baml_src/model_spec.baml` is
  the plain data that crosses the boundary, because a client object cannot cross it in either direction. BAML builds the
  client from the spec: `client_builders` has one row for each provider. Each BAML entry point accepts `client: ai.Client`
  and `model: ModelSpec`. The precedence is `client`, then `model`, then the declared client. `client` serves the offline
  tests, and the Python wrappers do not expose it.
- `baml_src/local_explanations.baml` and `src/ebaml/local/` produce local (per-prediction) explanations. Python
  computes the facts exactly from EBM scores and confidence intervals (counterfactual, sufficient reason, completions;
  arXiv:2010.12265). The LLM only puts them in words. Classifiers and regressors without interactions work.
- `src/ebaml/graphs/` (`ebm_graph.py`, `graph_text.py`) extract and simplify an `EBMGraph` and convert it to and from text.
  `terms.py` finds the term of each feature: index the term attributes (`term_scores_`, `bin_weights_`) through it. The
  token budget is an estimate from the words and digits of the text (`token_budget.py`, `token_weights.py`). A
  `TokenLearner` in `llm/token_learning.py` keeps weights for each model and can learn them. `llm/pipelines.py`
  writes each LLM call once, as a generator that yields the `SDKCall` steps of `llm/sdk_steps.py`. `llm/drivers.py`
  runs them: the sync driver (a thread pool for `describe_ebm`) and the async driver (a task group). The public
  functions of `llm/descriptors.py` and their `_async` twins in `llm/async_descriptors.py` share each pipeline, so a
  fix in one form reaches the other. `llm/ebm_description.py` holds `EBMDescription` and the partial results.
- `rust/guards` holds the input checks and the index arithmetic of `rust/binding`, with Verus contracts that say each
  check meets the hypotheses of the Lean theorems. Nagini proves the `# @` contract comments of Python modules such as
  `edit/head_positions.py`. See `.claude/rules/verification.md`.
- `rust/kernels` holds the kernels: Rust functions whose Lean translation (Charon, Aeneas) a theorem of
  `proofs/EBaMlProofs/Kernels/` proves equal to the Lean kernel of `proofs/kernels`. `docs/float-kernels.md` has
  the steps for a new kernel.
- `src/ebaml/benchmark.py` and `benchmark/` follow the TalkToEBM benchmark. `is_correct` parses and compares
  values.
- `baml_src/tests/` holds the BAML tests: one `<source>_test.baml` for each source file, `support.baml` for the fakes that
  several files share, and `live/` for the tests that send real requests. `notebooks/` uses marimo. `docs/` uses Zensical
  (`zensical.toml`). The guides live in `docs/`. The README is the PyPI page: a short pitch with absolute links only
  (`tests/contract/test_readme.py`), and the site includes its parts through `--8<--` markers, so keep them intact.
</architecture>

<layout>
`src/ebaml/` has four layers: `core`, `graphs`, `local` and `llm`, with `benchmark.py` alone. A layer imports only the
layers below it, and only `llm/drivers.py` imports `baml_sdk`. Read `.claude/rules/architecture.md` before you add a
module. import-linter, `scripts/architecture/layout.py` and the semgrep rules in `semgrep/` enforce it. Each fails
`prek run --all-files`.
</layout>

<conventions>
Rules in `.claude/rules/` load automatically. Follow them, and keep these points in mind:

- Read `.claude/rules/semantic-contracts.md` before you change an explanation, a prompt or a proof-covered algorithm.
- Run `prek run --all-files` before you report a task as done. The hooks enforce the project's quality bar.
- Use `structlog`, `msgspec` and `attrs`. The project replaces `logging`, `json` and `dataclasses` with them.
- Return an attrs class, not a `dict` or a `tuple` of fields (`.claude/rules/types.md`). Semgrep enforces it.
- `beartype` checks the type hints of `ebaml` at run time, so write exact hints (`.claude/rules/types.md`).
- Keep each unit small: a file at 800 lines or fewer, a function at 100 lines or fewer, a class at 15 public and 10
  private methods or fewer. Split by logical structure (`.claude/rules/size.md`). `check_size` enforces it.
- Evaluate each new loop for a progress bar (`.claude/rules/progress-bars.md`). A person or an agent that waits for
  slow steps, such as LLM requests, needs one. Use `progressbar2`, because ruff bans `tqdm`.
- Search before you add a shared `Protocol`, `ABC` or cross-module helper, and register a new shared contract in
  `architecture/abstractions.yml` (`.claude/rules/reuse.md`). Reuse a contract that the layers allow, because a second
  contract for one job drifts from the first.
- Pick the test suite by the question it answers: unit, integration, API or contract (`.claude/rules/testing.md`). An
  integration test runs the real `baml_sdk` against a local LLM server, and never reaches a real provider.
- Ship each bug fix with a guard: a unit test or a semgrep rule that fails on the old code (`.claude/rules/bug-fixes.md`).
- Commit in small steps, each with one purpose and a conventional commit message (`type(scope): description`).
  Write the PR title the same way, and fill the PR template (`.claude/rules/commits-and-prs.md`). Hooks and CI check it.
- Create and push as many branches as the work needs, without asking first: the user gives standing permission for it,
  in every session, remote ones included. One topic per PR often needs a second branch, for example a follow-up PR
  stacked on an open one, or a small unrelated fix from `main`.
- Add a changelog fragment (`uv run scriv create`) for each user-visible change. Leave `CHANGELOG.md` and the version
  alone: the release workflow sets them after the merge (`.claude/rules/changelog-and-versioning.md`).
- Write a reason next to each `noqa`, `type: ignore`, pragma, skipped test and config ignore (` -- reason`, or a
  `# reason:` block in TOML). Check with `uv run python -m scripts.ignores.check`. Fix the code or ask the user when a
  hook fails. Leave `scripts/ignores/check.py`, `scripts/ignores/sites.py` and the hook unchanged.
- Describe the code as it is now, and do not compare with an earlier version: the changelog and `docs/migration.md` hold
  the history (`.claude/rules/writing-style.md`).
- Keep the public API stable: a break needs a MAJOR version, after a deprecation in a MINOR one. `docs/stability.md` says
  what the public API covers, and `ebaml.core.deprecation.warn_deprecated` marks a name
  (`.claude/rules/changelog-and-versioning.md`).
- Rename an internal name everywhere in the same change, including prompt keys, BAML tests and MCP output. Keep no alias or
  convenience property of the old name to shrink a diff. A public name gets a deprecated alias until the next MAJOR
  version (`.claude/rules/renames.md`). Give a value that crosses into a prompt the name of its
  Python field. `tests/contract/test_fact_keys.py` enforces the keys of the prompts.
- Give every variable, parameter and coefficient a descriptive name (`word_weight`, not `alpha`; `bin_index`, not `i`). See
  `.claude/rules/naming.md`.
- Write documentation in ASD-STE100 style, and write LLM prompts to Anthropic's prompting guide. See
  `.claude/rules/writing-style.md`.
- Ruff selects all rules with line length 120. Tests live in `tests/unit/ebaml/`.
- Hold the Rust and the Lean code to the same bar: clippy with the pedantic groups and `-D warnings`, the style linters
  of Mathlib with each warning an error, 120 columns, the size limits and a reason for each workaround. Read
  `.claude/rules/rust.md` or `.claude/rules/lean.md` before you change `rust/` or `proofs/`.
- Keep the agent skill in `src/ebaml/.agents/skills/ebaml/` true. It ships in the wheel and teaches the coding agents of
  users the public API, so a change of the API, a default or a limit changes the skill in the same commit. Its code
  blocks run in `docs-examples`, and `tests/contract/test_agent_skill.py` checks its names and links.
- Import public names from `ebaml` in examples, docs and notebooks (`from ebaml import describe_ebm`), so that they show the
  public API. A guard test fails on a deep import of an exported name.
- The `python` code blocks of `README.md` and `docs/*.md` and the docstring `Examples` run as tests, so the site shows
  only code that works. `tests/docs/conftest.py` gives them `X`, `y` and fake LLM replies. Put other setup in a
  `<!-- invisible-code-block: python -->` comment, which the site does not show.
- Keep each search exact by default. Offer a faster, inexact form as an option that the caller chooses
  (`MipCover(extra_cost=...)`), give it a stated bound where one exists, and let the result name the weaker guarantee
  (`MinimalityStatus`), so that no reader takes a shortcut for the optimum. Measure the time and the loss of each
  shortcut in `benchmark/comparison/`, because the papers report that tradeoff.
- Give each number of a comparison report a source that a check can open: a result file that the suite wrote, with the replies of its LLM, or an entry
  of `benchmark/comparison/reports/numbers.yml` for a setting or a published number. Never edit a result by hand, and
  never report a run that has no result file, because no rerun can find a wrong number there. When a rerun contradicts
  the text, keep the new result and change the text (`benchmark/comparison/README.md`, "How the results stay honest").
- Keep an exploratory result apart from a confirmatory one: a run that costs money needs a merged plan of
  `benchmark/comparison/plans/`, and a report claims "better" or "equal" only from a test that a plan named before the run.
  The reason: with many runs and many scores, chance alone gives a winner (`benchmark/comparison/README.md`, "Explore, or confirm").
- Back each exact mathematical claim ("optimal", "minimal", "exact") with a Lean proof and a Typst paper in `proofs/`,
  and keep both true when the code changes (`.claude/rules/proofs.md`).
- Leave `src/baml_sdk/` and `.pyi` files unedited. Regenerate them with `baml generate`.
</conventions>
