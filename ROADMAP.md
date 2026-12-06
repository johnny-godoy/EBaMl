# Roadmap

This file lists the planned releases of EBaMl. Each planned milestone has an implementation plan in `docs/plans/`. An
agent or a contributor can use the plan as the full task description. The PR that completes a milestone sets its status
to "Done". It also deletes the plan, unless a later milestone uses the same plan.

## Goals

EBaMl will reach three goals:

1. **Any LLM.** A user chooses the model and the provider from Python. A user does not edit the package.
2. **Any EBM.** Every feature works for binary classifiers, multiclass classifiers and regressors.
3. **EBM2MCP.** An MCP server gives an agent an EBM to read, to explain locally and to edit to meet business
   requirements. The editing part replaces [GAM Changer](https://github.com/interpretml/gam-changer), which has had no
   release since 2023.

## Milestones

| Version | Milestone | Plan | Needs | Status |
| --- | --- | --- | --- | --- |
| 0.0.3 | Release of the changes that are on `main`. | None | | Done |
| 0.1.0 | Custom model providers: `model=` on every function that calls an LLM. | None | | Done |
| 0.2.0 | Model kinds: graphs and descriptions of multiclass classifiers, and local result types for every kind. | None | | Done |
| 0.3.0 | Custom audiences: `Audience` is a base class, and a user writes an audience with its own rules. | None | | Done |
| 0.4.0 | EBM2MCP: tools to read an EBM and to explain one prediction. | None | 0.1.0, 0.2.0, 0.3.0 | Done |
| 0.5.0 | Local explanations of regressors. | None | 0.4.0 | Done |
| 0.6.0 | Local explanations of multiclass classifiers. | None | 0.5.0 | Done |
| 0.7.0 | Model editing in Python, in `ebaml.edit`: the edits of GAM Changer that keep the bins, with a history. | [model-editing](docs/plans/model-editing.md) | 0.4.0 | Done |
| 0.8.0 | EBM2MCP: edit tools. | [mcp-edit-tools](docs/plans/mcp-edit-tools.md) | 0.7.0 | Done |
| 0.9.0 | GAM Changer parity: edits of the bins, the effect of an edit on data and on subgroups, business constraints, and `.gamchanger` files. | [model-editing](docs/plans/model-editing.md) | 0.8.0 | Done |
| 0.10.0 | Editing of every model kind. Every feature works for every model kind. | [model-editing](docs/plans/model-editing.md) | 0.6.0, 0.9.0 | Done |
| 0.11.0 | Documentation for new users: what an EBM is, why it matters, a short README and the guides on the site. | None | 0.10.0 | Done |
| 0.12.0 | Quality checks of the documentation site: accessibility, links, HTML, performance and layout. | None | 0.11.0 | Done |
| 0.13.0 | Actionable recourse: immutable features, allowed values, cost strategies and several plans for the counterfactual, with proofs. | None | 0.10.0 | Done |
| 0.14.0 | Graphs for vision models: text, vision and mixed modes, with a safe fallback or a specific error for a model without image input. | None | 0.10.0 | Done |
| 0.15.0 | Async API: a native `_async` form of each public function that calls an LLM, next to the sync form, with one shared implementation, partial results of `describe_ebm`, and an MCP server that serves calls at the same time. | None | 0.14.0 | Done |
| 0.16.0 | Benchmarks: one `benchmark/` directory for accuracy and performance, profiles of the whole system with the sync and the async forms, and fixes of the hotspots that do not change a fact. | None | 0.13.0, 0.15.0 | Done |
| 0.17.0 | Python 3.12 and later: the package supports every CPython release from 3.12, and a CI matrix tests each one. | [python-versions](docs/plans/python-versions.md) | 0.16.0 | Done |
| 0.18.0 | Verified float kernels: every algorithm that a Lean theorem covers runs as compiled Rust code, with the theorems at `ℝ`, a floating-point refinement theorem for the `Float` code, and a proof through Aeneas that the Rust code computes it, in platform wheels. The Python versions are deleted. | [lean-kernels](docs/plans/lean-kernels.md) | 0.16.0, 0.17.0 | Planned |
| **1.0.0** | **Stable API.** No breaking change without a new MAJOR version. | [stable-api](docs/plans/stable-api.md) | 0.11.0, 0.12.0, 0.13.0, 0.14.0, 0.15.0, 0.16.0, 0.17.0, 0.18.0 | Planned |

CI tests Linux with every Python version from 3.12 to 3.15. A pull request runs the oldest and the newest version, and
a push to `main` runs all of them. The plan of 0.18.0 builds the wheels of the kernels for each platform, and the plan
of 1.0.0 adds the other operating systems. Each plan makes the package claim only what the matrix passes.

Interaction terms are not on the list yet. The graph descriptions skip them, and the local explanations do not accept a
model that has them. The README table "Supported models" shows the state of each feature. Full support needs a
two-dimensional graph text and new proofs of the local explanations.

The plan of that milestone must keep one test: an additive model gives the same guarantees through both code paths. A
model whose interaction effects are all zero must satisfy the same semantic contracts as the model without the terms. A
tie can give a different valid set, so the test compares the guarantees and not the sets.

## Versions

EBaMl follows [Semantic Versioning 2.0.0](https://semver.org/) strictly. The package has no users yet, so 1.0.0 comes
last: it freezes the API only after every feature of the table is on `main`.

- Each pull request with a user-visible change adds a changelog fragment. After the merge, a workflow releases it with
  a new version.
- Before 1.0.0, any release can break the API. Such a change is marked **BREAKING** in the changelog. A release between
  two milestones raises the PATCH number, and the release that completes a milestone takes the version in the table.
- From 1.0.0, a breaking change needs a new MAJOR version, after a deprecation of at least one MINOR version.

`.claude/rules/changelog-and-versioning.md` has the full rule.
