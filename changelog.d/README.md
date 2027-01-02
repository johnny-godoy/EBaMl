# Changelog fragments

Each pull request with a user-visible change adds one fragment to this directory. After the merge, the release workflow
gives the fragments a version and moves them into `CHANGELOG.md`.

1. Run `uv run scriv create`. The command writes a new file here from a template.
2. Uncomment the section of each category that applies: `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed` or
   `Security`.
3. Write one line for each change, for the users of the package.
4. Mark a breaking change with `**BREAKING:**` at the start of its line. It makes the next release a MAJOR one. Link
   <https://johnny-godoy.github.io/EBaMl/migration/> in the fragment, and add a section for the version to
   `docs/migration.md`.
5. Commit the fragment with the change.

Do not edit `CHANGELOG.md` or the version in `pyproject.toml`. The release workflow changes them. A pull request that
completes a milestone is the only exception: it sets the version of the milestone in `pyproject.toml`.

`uv run python -m scripts.release.changelog` checks the fragments. `.claude/rules/changelog-and-versioning.md` has the
full rule.
