# Plan: stable API (1.0.0)

You are a senior Python engineer who maintains libraries with a stable public API. You will implement one milestone in
the EBaMl repository. Read `CLAUDE.md` and every file in `.claude/rules/` first, because the project's
hooks enforce those rules and `prek run --all-files` must pass before you finish.

<goal>
Release 1.0.0, the last milestone: declare the public API, and add the checks that stop an accidental
breaking change. After this release, a breaking change of the public API needs a new MAJOR version
(`.claude/rules/changelog-and-versioning.md`). This milestone adds no feature. A release that only stabilizes is easy
to review.
</goal>

<context>
- 1.0.0 needs 0.18.0 and every milestone before it. By then every other planned milestone is on `main`: the model providers, the model
  kinds, the custom audiences, the MCP server with its read, explain and edit tools, the local explanations of every
  model kind with recourse plans, model editing with GAM Changer parity, graphs for vision models, the native
  async API, the benchmarks and the verified kernels in Lean.
- `docs/stability.md` says what the public API covers. The user decided the contract: the Python API is `ebaml.__all__`,
  the submodules and `ebaml.benchmark` are internal, and no class blocks a subclass. A name of a submodule needs no
  underscore to be internal, so do not rename it.
- `docs/api.md` lists each name of `ebaml.__all__`, and `tests/unit/docs/test_api_reference.py` keeps the two equal.
- `.claude/rules/writing-style.md` has a section "Current state, not history" that says the package makes no promise of
  backward compatibility. That stops being true at 1.0.0.
</context>

<steps>
1. **Check the Python API.** `scripts/release/api_breaks.py` compares `ebaml.__all__` with the base branch through griffe, and
   it passes a break only if a fragment has a **BREAKING** entry. Extend it for 1.0.0: compare with the last released tag
   when a pull request targets a release, and fail a break that has no MAJOR version. Until `v1.0.0` exists, the base
   branch is the reference.
2. **Check the BAML entry points.** Add a snapshot test of the signatures of the public `baml_sdk` functions, read from
   the generated stub as `tests/unit/ebaml/conftest.py` does, so a changed BAML signature shows in review.
3. **Check the MCP schemas.** The snapshot test in `tests/unit/ebaml/mcp/test_server.py` exists. Make sure CI runs it.
4. **Add deprecation support.** Add one small helper that emits a `DeprecationWarning` with the release that will
   remove the name, and a semgrep rule or a test that every deprecated name has a `Deprecated` changelog entry.
5. **Update the rules.** Rewrite "Current state, not history" in `.claude/rules/writing-style.md`: the docs describe
   the current state, and deprecated items stay in the docs, marked as deprecated, until their removal. Update
   `CLAUDE.md` if it mentions the pre-1.0 policy.
6. **Test every claimed platform.** 0.17.0 added the matrix of Python versions on Linux
   (`docs/plans/python-versions.md`). Add the operating systems and decide what the package claims:
   - Add macOS and Windows to the matrix. A full matrix on each pull request costs runner time. Keep the pull request
     jobs of 0.17.0, and run the other systems on the schedule and in the release workflow.
   - Run `scripts/release/smoke_install.py` on each matrix entry in the release workflow, so a release installs on every claimed
     platform. The script uses `bin/python`, so make it find `Scripts/python.exe` on Windows.
   - Make the claim match the result. Set the classifiers `Operating System ::` of `pyproject.toml` to what the matrix
     passes. Extend the contract test of 0.17.0 to the operating systems. Update the "Requirements" list of `docs/setup.md`
     and the table "Compatibility" of `docs/releasing.md`.
7. **Version the documentation.** The site shows `main`. Publish a copy for each released version, with a selector, or
   write on the site which version it shows. Check that Zensical supports versions before you choose.
8. **Write the migration guide.** Add `docs/migration.md` with one section for each MAJOR version, linked from the
    changelog entries that carry **BREAKING**. Add a second reviewer to the ruleset of `main` if the project has a second
    maintainer by then (`docs/releasing.md`, "Review rules").
9. **Update the user docs.** Make the README table "Supported models" true.
</steps>

<release>
This PR completes the milestone: it sets `version = "1.0.0"` in `pyproject.toml` and runs `uv lock`. Its changelog
fragment lists the public API and links `docs/stability.md`. The release workflow tags and publishes 1.0.0 after the
merge. From then on, `scripts/release/version.py` raises the MAJOR, MINOR or PATCH number from the fragments.
</release>

<done>
- A change of a public name, a BAML entry point or an MCP schema fails a check in CI. `scripts/release/api_breaks.py`
  already fails a break of `ebaml.__all__` without a **BREAKING** fragment. Extend it to compare with the last tag, and to
  fail a break without a MAJOR version.
- CI and the release workflow cover every platform and Python version that the package claims.
- `prek run --all-files`, `uv run pytest`, mutation testing and the strict docs build pass.
</done>
