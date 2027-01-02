# Changelog and versioning

## Add a changelog fragment, and let the release workflow release it

Every merge to `main` reaches the users of the repository, so each merge with a user-visible change is released at
once. Agents forgot to raise the version and left changes under `[Unreleased]`, so the version did not say what users
had. A fragment per pull request and a release workflow after the merge make the release automatic, and two open pull
requests never conflict on the version or the changelog.

- In a PR with a user-visible change, run `uv run scriv create`, uncomment the right category sections of the new file
  in `changelog.d/`, and write the entries there. Commit the fragment with the change. `changelog.d/README.md` has the
  steps.
- Mark a breaking change with `**BREAKING:**` at the start of its entry, or put it under `Removed`. It makes the next
  release a MAJOR one, so get the approval of the user first. Link the migration guide in the fragment
  (<https://johnny-godoy.github.io/EBaMl/migration/>), and add a section for the MAJOR version to `docs/migration.md`.
- Do not edit `CHANGELOG.md` or `version` in `pyproject.toml`. After the merge, `.github/workflows/release.yml` chooses
  the version (`scripts/release/version.py`), runs `uv version`, moves the fragments into `CHANGELOG.md` with `scriv collect`,
  and pushes the release commit and the tag `vX.Y.Z`. It then creates the GitHub release of the tag, with the
  `CHANGELOG.md` entry as notes (`scriv print`) and the built files. Do not push tags or create releases by hand.
- The one exception: the PR that completes a milestone also sets `version` in `pyproject.toml` to the
  milestone version (for example 1.2.0) and runs `uv lock`. The release workflow then uses that version.
- A PR with no user-visible change (tests, CI, hooks, contributor docs, plans, an internal refactor) gets no fragment.
  If it changes `src/ebaml/`, `baml_src/` or `benchmark/`, add the label `no-changelog` to the PR.
- Guards: the `check-changelog` hook (`scripts/release/changelog.py`) checks the fragments, the headings and the
  version. `.github/workflows/changelog.yml` (`scripts/release/fragment.py`) fails a PR that changes those paths with no
  fragment and no `no-changelog` label.

## Semantic versioning

The project follows [Semantic Versioning 2.0.0](https://semver.org/) strictly. The single source of truth is `version`
in `pyproject.toml`. The fragments decide each version, except the version of a milestone, which the user decides.

| Breaking change | New feature | Fix, docs, internal change |
| --- | --- | --- |
| MAJOR, after a deprecation in a MINOR | MINOR | PATCH |

- The public API is the names of `ebaml.__all__`, the BAML entry points that `baml_sdk` exposes, the MCP tool names and
  argument schemas, and the flags of the installed commands. Submodules, `ebaml.benchmark`, prompt wording, LLM output
  text and log events are not part of it. `docs/stability.md` is the contract for users: change it with this rule.
- Do not block a user who extends a class (no `@final`, no check in `__init_subclass__`). `docs/stability.md` says which
  classes keep a promise for a subclass.
- `ebaml.experimental` is outside the public API. It can change in any release, so say so in its docstrings. Put a
  feature there while its API is not settled, and move it out when it is. The layout check accepts layers only, so
  add `experimental` to the layers contract and to `architecture.md` with its first feature.
- Deprecate before you remove: keep the old name for at least one MINOR, call
  `ebaml.core.deprecation.warn_deprecated` in it, and add a `Deprecated` entry that quotes the name. Remove it only in a
  MAJOR. `tests/unit/ebaml/core/test_deprecation.py` checks the entry and the release of the removal.
- `scripts/release/api_breaks.py` compares `ebaml.__all__` with the newest release tag, and fails a break whose next
  version is not a MAJOR one. The snapshots of `tests/api/` and `tool_schemas.json` show a change of a BAML function or
  an MCP tool, and the author marks a break there by hand.
- Never invent a version. `scripts/release/version.py` derives it from the table above, and a milestone PR takes it from
  the user.

## Changelog

- Keep `CHANGELOG.md` at the repo root in [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) format, with
  no `[Unreleased]` section: the pending entries are the fragments in `changelog.d/`. scriv inserts each release below
  the line `<!-- scriv-insert-here -->`.
- Group entries under: `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Security`. Omit empty groups.
- Write entries for users, not for the diff: say what changed and why it matters, one line each. Skip pure internal churn (formatting, test-only edits, CI tweaks).
- The changelog is for people who use the package: public API changes, BAML function signatures, prompt behavior, bug fixes and dependency changes that affect them. Leave out repository metadata and developer tooling (`CITATION.cff`, `dependabot.yml`, issue and PR templates, CI workflows, test suites, prek hooks, contributor docs, `docs/plans/`), even when the change is new.
- scriv writes no compare links at the bottom of the file. Do not add them by hand.
