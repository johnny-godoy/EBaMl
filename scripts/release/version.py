"""Print the version that the release workflow gives to the pending changelog fragments.

The release workflow runs this after each merge to ``main``. If ``changelog.d/`` holds no fragment, it prints nothing,
and nothing is released. Else it prints the next version, by the table of
``.claude/rules/changelog-and-versioning.md``:

- A version in ``pyproject.toml`` above the newest ``CHANGELOG.md`` heading is the version of a milestone, which the
  pull request set. It is used as it is.
- Before 1.0.0, every release raises the PATCH number.
- From 1.0.0, a fragment with a ``Removed`` category or a ``**BREAKING:**`` entry raises the MAJOR number, a fragment
  with ``Added``, ``Changed`` or ``Deprecated`` raises the MINOR number, and any other fragment raises the PATCH number.

The script fails if ``scripts.release.changelog`` finds a problem. Run it from the repo root:
``uv run python -m scripts.release.version``.
"""

import sys
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path

from scripts.release import changelog
from scripts.release.changelog import Version

MAJOR_CATEGORIES = frozenset({"Removed"})
MINOR_CATEGORIES = frozenset({"Added", "Changed", "Deprecated"})


def bump(newest: Version, fragments: Iterable[str]) -> Version:
    """Raise a released version by the largest change that the fragments hold.

    Parameters
    ----------
    newest: Version
        The version of the newest ``CHANGELOG.md`` heading.
    fragments: Iterable[str]
        The content of each pending fragment.

    Returns
    -------
    Version
        The next version.

    """
    major, minor, patch = newest
    if major == 0:
        return major, minor, patch + 1
    texts = list(fragments)
    categories = {category for text in texts for category in changelog.fragment_categories(text)}
    if categories & MAJOR_CATEGORIES or any(changelog.has_breaking_entry(text) for text in texts):
        return major + 1, 0, 0
    if categories & MINOR_CATEGORIES:
        return major, minor + 1, 0
    return major, minor, patch + 1


def next_version(version: Version, newest: Version, fragments: Mapping[str, str]) -> Version | None:
    """Choose the version of the next release.

    Parameters
    ----------
    version: Version
        The ``version`` in ``pyproject.toml``.
    newest: Version
        The version of the newest ``CHANGELOG.md`` heading.
    fragments: Mapping[str, str]
        The content of each pending fragment, by file name.

    Returns
    -------
    Version | None
        The next version, or ``None`` if no fragment waits for a release.

    """
    if not fragments:
        return None
    if version > newest:
        return version
    return bump(newest, fragments.values())


def pending_version(root: Path) -> Version | None:
    """Choose the version of the next release of a repository whose changelog check passes.

    Parameters
    ----------
    root: Path
        The root of the repository.

    Returns
    -------
    Version | None
        The next version, or ``None`` if no fragment waits for a release, or if the project has no valid version or no
        release heading.

    """
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    fragments = changelog.read_fragments(root / pyproject["tool"]["scriv"]["fragment_directory"])
    version = changelog.parse_version(pyproject["project"]["version"])
    released = changelog.released_versions((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    if version is None or not released:
        return None
    return next_version(version, released[0], fragments)


def main() -> int:
    """Print the next version, or nothing if no fragment waits for a release.

    Returns
    -------
    int
        The process exit code: 0 on success, 1 if the changelog check finds a problem.

    """
    if changelog.main():
        return 1
    chosen = pending_version(changelog.ROOT)
    if chosen is not None:
        sys.stdout.write(f"{changelog.format_version(chosen)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
