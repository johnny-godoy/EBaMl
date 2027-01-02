"""Fail when a change breaks the public API and the next release does not say so with its version.

The public API of ``ebaml`` is the names that ``ebaml.__all__`` lists. This check loads the package at a reference
revision and at the working tree with griffe, and it lists each change that can break the code of a user: a removed
name, a removed or renamed parameter, a changed default, a changed type and so on.

Each merge to ``main`` is released, so the reference is the newest release tag, and a break must raise the MAJOR number
of the next version (``scripts/release/version.py``). A fragment in ``changelog.d/`` with an entry that starts with
``**BREAKING:**`` raises it. Semantic Versioning allows a break in each release before 1.0.0. So while no tag of 1.0.0
or later exists, the reference is the base revision, and a fragment that announces the break is enough.

Run it from the repo root with a base revision: ``uv run python -m scripts.release.api_breaks --base origin/main``. It
reads the tags of the local repository, so fetch them first.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

import attrs
import cyclopts
import griffe

from scripts.fixed_command import run_fixed
from scripts.release.changelog import Version, format_version, has_breaking_entry, parse_version, read_fragments
from scripts.release.version import pending_version

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ebaml"
SEARCH_PATHS = [ROOT / "src"]
FRAGMENTS = ROOT / "changelog.d"
FIRST_STABLE: Version = (1, 0, 0)


@attrs.frozen
class Verdict:
    """Whether the next release may hold the breaks of the API, and what to tell the author."""

    passes: bool
    message: str


def as_module(loaded: griffe.Object | griffe.Alias) -> griffe.Module:
    """Narrow what griffe loads for a package name to a module.

    Parameters
    ----------
    loaded : griffe.Object | griffe.Alias
        The result of ``griffe.load`` or ``griffe.load_git``.

    Returns
    -------
    griffe.Module
        The same object.

    Raises
    ------
    TypeError
        If the name is not a module, for example if a search path holds another kind of object of that name.

    """
    if not isinstance(loaded, griffe.Module):
        message = f"{PACKAGE} is not a module, but {type(loaded).__name__}"
        raise TypeError(message)
    return loaded


def exported_paths(package: griffe.Module) -> dict[str, str]:
    """Map each exported name of a package to the path of the object that defines it.

    Parameters
    ----------
    package : griffe.Module
        The loaded package.

    Returns
    -------
    dict[str, str]
        The path of the defining object for each name in ``__all__``. A name that cannot be resolved is left out.

    """
    paths: dict[str, str] = {}
    for export in package.exports or []:
        member = package.members.get(str(export))
        if member is not None:
            paths[str(export)] = member.final_target.path if isinstance(member, griffe.Alias) else member.path
    return paths


def api_breaks(old: griffe.Module, new: griffe.Module) -> list[str]:
    """List the breaking changes of the public API between two revisions of a package.

    Parameters
    ----------
    old : griffe.Module
        The package at the base revision.
    new : griffe.Module
        The package at the working tree.

    Returns
    -------
    list[str]
        One line for each name that left ``__all__`` and each breaking change of an exported object. A move of an
        object to another module is no break while ``__all__`` exports its name, because the submodules are internal.

    """
    old_paths = exported_paths(old)
    new_paths = exported_paths(new)
    new_names = {str(export) for export in new.exports or []}
    breaks = [f"{old.name}.{name}: removed from __all__" for name in old_paths if name not in new_names]
    kept_names = old_paths.keys() & new_paths.keys()
    kept_paths = {old_paths[name] for name in kept_names}
    # griffe reports a change of a moved object at its new path
    public = {*old_paths.values(), *(new_paths[name] for name in kept_names)}
    for change in griffe.find_breaking_changes(old, new):
        path = change.obj.path
        if change.kind is griffe.BreakageKind.OBJECT_REMOVED and path in kept_paths:
            continue
        if any(path == prefix or path.startswith(f"{prefix}.") for prefix in public):
            breaks.append(f"{path}: {change.kind.value}")
    return sorted(set(breaks))


def newest_stable_release(repository: Path) -> Version | None:
    """Find the newest release tag from 1.0.0 on.

    Parameters
    ----------
    repository : Path
        The root of a git repository.

    Returns
    -------
    Version | None
        The version of the tag ``v<version>``, or ``None`` if the repository has no such tag.

    """
    tags = run_fixed(["git", "tag", "--list", "v*"], cwd=repository, check=True).stdout.split()
    versions = [version for tag in tags if (version := parse_version(tag.removeprefix("v"))) is not None]
    return max((version for version in versions if version >= FIRST_STABLE), default=None)


def judge(released: Version | None) -> Verdict:
    """Decide whether the next release may break the API.

    Parameters
    ----------
    released : Version | None
        The newest stable release, or ``None`` before 1.0.0.

    Returns
    -------
    Verdict
        The decision, with the version that holds the breaks or the step that fixes the failure.

    """
    if released is None:
        if any(has_breaking_entry(fragment) for fragment in read_fragments(FRAGMENTS).values()):
            return Verdict(passes=True, message="A fragment announces it.")
        return Verdict(
            passes=False,
            message="Add an entry that starts with **BREAKING:** to a changelog fragment, or restore the API.",
        )
    pending = pending_version(ROOT)
    if pending is not None and pending[0] > released[0]:
        return Verdict(passes=True, message=f"The next version is {format_version(pending)}.")
    chosen = "has no fragment" if pending is None else f"is {format_version(pending)}"
    return Verdict(
        passes=False,
        message=(
            f"The next release {chosen}, and a break needs version {released[0] + 1}.0.0. Restore the API and "
            "deprecate the name (ebaml.core.deprecation), or ask the maintainer for a MAJOR release: an entry that "
            "starts with **BREAKING:** in a changelog fragment makes one."
        ),
    )


app: cyclopts.App = cyclopts.App(
    name="check_api_breaks",
    help=__doc__.splitlines()[0] if __doc__ else None,
    result_action="return_value",
)


@app.default
def check_api_breaks(*, base: str) -> int:
    """Compare the public API with the newest stable release, or with a base revision before 1.0.0.

    Parameters
    ----------
    base : str
        The git revision to compare with while no release from 1.0.0 on exists, for example ``origin/main``.

    Returns
    -------
    int
        0 if the API has no break or the next release may hold it, 1 otherwise.

    """
    released = newest_stable_release(ROOT)
    reference = base if released is None else f"v{format_version(released)}"
    old = as_module(griffe.load_git(PACKAGE, ref=reference, repo=ROOT, search_paths=["src"]))
    new = as_module(griffe.load(PACKAGE, search_paths=SEARCH_PATHS))
    breaks = api_breaks(old, new)
    if not breaks:
        return 0
    verdict = judge(released)
    listing = "\n".join(f"  {line}" for line in breaks)
    stream = sys.stdout if verdict.passes else sys.stderr
    stream.write(f"The public API breaks against {reference}:\n{listing}\n{verdict.message}\n")
    return int(not verdict.passes)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments of the command line, without the program name. ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        The exit code of the command.

    """
    return int(app(None if argv is None else list(argv)))


if __name__ == "__main__":
    sys.exit(main())
