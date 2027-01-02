---
description: What the release workflow of EBaMl checks, what a user can check, and what to do when a release fails.
---

# Releasing

A merge to `main` releases the pending changelog fragments. This page lists what the release workflow checks, what a
user can check, and what to do when a release fails. The workflow is `.github/workflows/release.yml`.

## What a release contains

| File | Purpose |
| --- | --- |
| `ebaml-<version>-py3-none-any.whl` | The wheel. It holds the generated `baml_sdk`, so it needs no BAML toolchain. |
| `ebaml-<version>.tar.gz` | The source distribution. |
| `SHA256SUMS` | The SHA-256 checksum of each distribution file. |
| `ebaml-sbom.cdx.json` | A CycloneDX 1.5 SBOM of the packages in `uv.lock`, the set that the release was tested with. |
| `ebaml-rust-sbom-<platform>.cdx.json` | A CycloneDX SBOM of the Rust crates in the wheel of that platform. |

The GitHub release has all these files. PyPI has the distribution files and an attestation for each.

## The order of the gates

1. **CI.** The workflow starts when the CI workflow of `main` ends. It stops unless CI passed on the head of `main`. A
   manual run checks the same. If `main` moved on while CI ran, the CI run of the newer commit releases it.
2. **Version.** `scripts/release/version.py` chooses the version from the fragments. The workflow pushes the release commit to
   the branch `release/v<version>`. The release commit changes only the version and `CHANGELOG.md`, so it has no CI run
   before the build. `main` and the tags do not change yet.
3. **Build.** The job builds from the release commit and checks, in this order:
   - the release commit has the version,
   - the wheel holds `baml_sdk`,
   - `twine check --strict` accepts the metadata of both files,
   - `pydistcheck` finds no unexpected file,
   - each file installs in a clean environment with no `baml` command, and `scripts/release/smoke_install.py` passes. It runs on each platform and Python version of
     the table [Compatibility](#compatibility). The test
     imports the package and the SDK, builds the graph text of a small EBM, and runs `ebaml-mcp --help`.
4. **Tag.** Only after the build and the smoke test pass, one atomic push moves `main` to the release commit, pushes the
   tag `v<version>` and deletes the release branch. If `main` moved on while the jobs ran, the push fails and changes
   nothing. The fragments then stay on `main`, and the CI run of the newer commit releases them. The GitHub release
   comes after the tag.
5. **Upload.** The publish job checks `SHA256SUMS` against the downloaded files. It then writes a PEP 740 attestation for each file, and `uv publish`
   uploads the files with their attestations. It runs only if the repository variable `PUBLISH_TO_PYPI` is `true`.
6. **Verify.** The last job installs the published version from PyPI in a clean environment and runs the smoke test
   again. PyPI can need some minutes to list a new version, so the job tries again for several minutes. The job also fails if
   PyPI has no attestation of a file.

A weekly workflow (`install-weekly.yml`) installs the wheel of `main` with the newest dependencies and with the lowest
versions that the requirements allow. It opens an issue if the smoke test fails. The smoke test found two faults that
the test suite cannot see, because the lockfile hides them: a `baml-bridge` that does not match the generated SDK, and
`mcp` 2.x.

## Check a release

Compare the checksum of a downloaded file with `SHA256SUMS`:

```bash
sha256sum --check --ignore-missing SHA256SUMS
```

Check the attestation of a file on PyPI. It names the repository and the workflow that built the file:

```bash
uvx pypi-attestations verify pypi --repository https://github.com/johnny-godoy/EBaMl \
  pypi:ebaml-<version>-py3-none-any.whl
```

The SBOM lists the locked packages. A user who installs from PyPI gets the newest releases that the requirements allow,
so the installed set can differ from the SBOM.

## The macOS arm64 wheel

GitHub often has no arm64 macOS runner to give, so no release waits for one. An Intel runner cross-builds the wheel,
and the build checks that its kernels are arm64 code. The tests of the wheel cannot run there. The workflow
`macos-arm64-daily.yml` installs the latest wheel from PyPI on an arm64 runner each day, runs the unit suite and opens
an issue if it fails. A day with no runner tests nothing, and the next day tries again.

## Recover from a failed release

PyPI never accepts the same file name twice, so a release is fixed with a new version.

| Failure | What to do |
| --- | --- |
| The daily test of the macOS arm64 wheel fails. | The release is public. Fix the defect in a pull request with a `Fixed` fragment. If the wheel does not load, yank the version. |
| The build or the smoke job fails. | Nothing is public: `main` and the tags do not change, and the cleanup job deletes the release branch. Fix the cause in a pull request with a fragment. The next merge releases the pending fragments. |
| The tag job fails. | Read the log. If `main` moved on, the CI run of the newer commit releases the fragments. Else fix the cause and run the workflow again by hand. |
| The upload fails before PyPI accepts a file. | Use "Re-run failed jobs" on the same workflow run. The jobs reuse the built files, so the upload sends the files that the build job tested. |
| The verify job fails. | Read the log. If the version does not install, or the smoke test fails, yank the version on PyPI (a yanked version stays installable only by an exact pin) and release a fix. |
| A published version has a defect. | Yank it on PyPI, fix the defect in a pull request with a `Fixed` fragment, and merge. The fix is a new PATCH version. |

To yank a version, open the page of the project on PyPI, choose "Manage", select the release, and choose "Yank". Give
the reason, because PyPI shows it.

## Hotfix

There is one branch of releases, `main`, so a hotfix is a normal pull request with a `Fixed` fragment. The release
workflow gives it the next PATCH version after the merge. Mark a fix that must wait for no other change by keeping the
pull request small. If `main` holds a change that is not ready, revert it in its own pull request first.

## Review rules

`.github/rulesets/main.json` requires the CI gates, the docs build, and the `Changelog` and `Commits` checks. It does
not require a human review: the repository has one maintainer, so the gates carry the review. An admin can push without
a pull request, and the release workflow uses that right (`RELEASE_TOKEN`) to push the release commit and the tag. The
ruleset makes no other use of the bypass. Add a required review when a second maintainer joins.

## Compatibility

"All platforms" are Linux on x86-64, Linux on arm64, macOS on x86-64 and Windows on x86-64. macOS on arm64 has its own row,
because GitHub often has no runner for it.

| What | When it runs | State |
| --- | --- | --- |
| Tests with coverage | Each pull request. | Linux on x86-64, Python 3.15. |
| Tests without coverage | Each pull request. | Linux on x86-64, Python 3.12. |
| Tests without coverage | Each push to `main`. | Linux on x86-64, Python 3.12, 3.13, 3.14 and 3.15. |
| Tests without coverage | Each week. | All platforms, Python 3.12, 3.13, 3.14 and 3.15. |
| Unit tests of the published wheel | Each day. | macOS on arm64, Python 3.12, 3.13, 3.14 and 3.15. |
| Unit tests of the built wheel | Each release. | All platforms, Python 3.12. |
| Clean install of the wheel | Each release, before and after the upload. | All platforms, Python 3.12, 3.13, 3.14 and 3.15. |
| Clean install of the sdist | Each release. | Linux on x86-64, Python 3.12, 3.13, 3.14 and 3.15. |
| Install with the newest and the lowest dependencies | Each week. | Linux on x86-64, Python 3.12, 3.13, 3.14 and 3.15. |
| Mutation testing | Each pull request. | Linux on x86-64, Python 3.13. |
| Tests on the next CPython pre-release | Each week. It does not gate. | Linux on x86-64, Python 3.16. |

One pair is left out of every row: Python 3.15 on Linux arm64. OR-Tools has no wheel for it, so the install fails.

`requires-python` is `>=3.12`, and the classifiers name 3.12, 3.13, 3.14 and 3.15. A release needs a green CI run of `main`,
which tests each of these versions. `tests/contract/test_python_versions.py` fails when the classifiers, `requires-python`
and the matrices of the workflows name different versions. To add a version, add its classifier and add it to each
matrix that the test reads. `tests/contract/test_platforms.py` does the same for the `Operating System ::` classifiers.

## The version of the documentation

The site describes the newest release, and each page names that version at its top. Each merge to `main` starts a
release, and the push of the release commit builds the site again with the new version. So the site has one version, and
no selector. To read the documentation of an earlier version, open the folder `docs/` at its tag, for example
<https://github.com/johnny-godoy/EBaMl/tree/v0.19.6/docs>. Each version has its entry in the [changelog](changelog.md).

## Versions and deprecation

A breaking change of the public API needs a new MAJOR version. The page [Stability](stability.md) says what the public
API covers, and how a name leaves it. Three checks find a break in a pull request:

| Part of the API | Check |
| --- | --- |
| `ebaml.__all__` | `scripts/release/api_breaks.py` compares it with the newest release tag. It fails unless the fragments give the next release a higher MAJOR number. |
| The BAML functions | The snapshot `tests/api/baml_functions.json` changes, so the reviewer sees the new signature. |
| The MCP tools | The snapshot `tests/unit/ebaml/mcp/tool_schemas.json` changes, so the reviewer sees the new schema. |

A snapshot cannot tell a break from an addition. The author marks a break of a BAML function or an MCP tool with a
**BREAKING** entry, and the release workflow then raises the MAJOR number.

To deprecate a name, call `ebaml.core.deprecation.warn_deprecated` in it and add a `Deprecated` entry. A unit test fails
if the entry is missing, or if the package reaches the release that must remove the name. A **BREAKING** entry links the
[migration guide](migration.md), and the guide has a section for the new MAJOR version. `scripts/release/changelog.py`
checks both.

## Saved files

The learned token weights are in `$XDG_CACHE_HOME/ebaml/token_weights.json`. A file that the package cannot read is
ignored with a `token_weights_unreadable` warning, and the package learns the weights again. A change of the file
format therefore needs no migration.
