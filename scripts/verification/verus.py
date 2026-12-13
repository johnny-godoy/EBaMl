"""Run Verus on the crate ``rust/guards``, and fail if a proof fails or the pins of Verus and vstd differ.

``rust/guards`` holds the checks and the index arithmetic of the binding ``ebaml.core._kernels``, with contracts in the
syntax of Verus. A plain build reads the contracts through the crate ``vstd`` of crates.io and erases them, so the
binding runs the code that Verus proves. Verus must read the same ``vstd`` as the build, so three places name one
version:

- ``VSTD_VERSION`` below is the ``vstd`` of the Verus release ``VERUS_RELEASE`` (its toolchain manifest),
- the ``vstd`` requirement of ``rust/guards/Cargo.toml`` selects the crate for the build,
- the ``vstd`` entry of ``Cargo.lock`` is the crate that the build reads.

The release needs the Rust toolchain ``RUST_TOOLCHAIN``, and ``rust-toolchain.toml`` pins the same toolchain for every
build, test and lint of the repository, so Verus reads the code that the rest of the checks read.

The command checks the pins, then runs ``cargo verus verify -p ebaml-guards``. Put the ``cargo-verus`` of the release
on the path, with its ``z3`` or with ``VERUS_Z3_PATH`` set.

Run it from the repo root: ``uv run python -m scripts.verification.verus``. ``--pins-only`` checks the pins and runs
no proof, so it needs no Verus. ``--print-pins`` prints the versions that the workflow installs.
"""

import re
import shutil
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

import cyclopts

from scripts.fixed_command import run_fixed

ROOT = Path(__file__).resolve().parents[2]
GUARDS_MANIFEST = ROOT / "rust" / "guards" / "Cargo.toml"
LOCKFILE = ROOT / "Cargo.lock"
TOOLCHAIN_FILE = ROOT / "rust-toolchain.toml"
VERUS_RELEASE = "0.2026.12.06.d8ac11a"
VSTD_VERSION = "0.0.0-2026-12-06-0432"
RUST_TOOLCHAIN = "1.100.1"
GUARDS_PACKAGE = "ebaml-guards"
_EXACT = re.compile(r"^=\s*(?P<version>\S+)$")


def required_vstd_version(manifest: str) -> str | None:
    """Read the exact ``vstd`` version that a crate manifest requires.

    Parameters
    ----------
    manifest : str
        The text of ``Cargo.toml``.

    Returns
    -------
    str | None
        The version of the requirement ``=<version>``, or ``None`` if the manifest has no exact ``vstd`` requirement.

    """
    requirement = tomllib.loads(manifest).get("dependencies", {}).get("vstd")
    if isinstance(requirement, dict):
        requirement = requirement.get("version")
    match = _EXACT.match(requirement) if isinstance(requirement, str) else None
    return match["version"] if match else None


def locked_vstd_versions(lockfile: str) -> list[str]:
    """Read each ``vstd`` version of ``Cargo.lock``.

    Parameters
    ----------
    lockfile : str
        The text of ``Cargo.lock``.

    Returns
    -------
    list[str]
        The locked versions, in the order of the lockfile.

    """
    return [str(package["version"]) for package in tomllib.loads(lockfile)["package"] if package["name"] == "vstd"]


def pinned_toolchain(toolchain_file: str) -> str | None:
    """Read the channel of a ``rust-toolchain.toml``.

    Parameters
    ----------
    toolchain_file : str
        The text of ``rust-toolchain.toml``.

    Returns
    -------
    str | None
        The channel, or ``None`` if the file names no channel.

    """
    channel = tomllib.loads(toolchain_file).get("toolchain", {}).get("channel")
    return channel if isinstance(channel, str) else None


def pin_problems(*, manifest: str, lockfile: str, toolchain_file: str) -> list[str]:
    """List the places that do not name the ``vstd`` or the Rust toolchain of the Verus release.

    Parameters
    ----------
    manifest : str
        The text of ``rust/guards/Cargo.toml``.
    lockfile : str
        The text of ``Cargo.lock``.
    toolchain_file : str
        The text of ``rust-toolchain.toml``.

    Returns
    -------
    list[str]
        One message for each place that differs. The list is empty if every place names ``VSTD_VERSION`` and
        ``RUST_TOOLCHAIN``.

    """
    problems = []
    required = required_vstd_version(manifest)
    if required != VSTD_VERSION:
        problems.append(
            f"rust/guards/Cargo.toml requires vstd {required}, and Verus {VERUS_RELEASE} has {VSTD_VERSION}",
        )
    locked = locked_vstd_versions(lockfile)
    if locked != [VSTD_VERSION]:
        problems.append(f"Cargo.lock holds vstd {locked}, and Verus {VERUS_RELEASE} has {VSTD_VERSION}")
    channel = pinned_toolchain(toolchain_file)
    if channel != RUST_TOOLCHAIN:
        problems.append(
            f"rust-toolchain.toml pins Rust {channel}, and Verus {VERUS_RELEASE} needs Rust {RUST_TOOLCHAIN}",
        )
    return problems


app: cyclopts.App = cyclopts.App(
    name="verus",
    help=__doc__.splitlines()[0] if __doc__ else None,
    result_action="return_value",
)


@app.default
def verus(*, pins_only: bool = False, print_pins: bool = False) -> int:
    """Check the pins of Verus and vstd, then run Verus on ``rust/guards``.

    Parameters
    ----------
    pins_only : bool
        Check the pins and run no proof.
    print_pins : bool
        Print the Verus release and its Rust toolchain as ``NAME=value`` lines for ``$GITHUB_ENV``, and do nothing
        else. The workflow installs these versions.

    Returns
    -------
    int
        0 if the pins agree and Verus proves the crate, 1 otherwise.

    """
    if print_pins:
        sys.stdout.write(f"VERUS_RELEASE={VERUS_RELEASE}\nRUST_TOOLCHAIN={RUST_TOOLCHAIN}\n")
        return 0
    problems = pin_problems(
        manifest=GUARDS_MANIFEST.read_text(encoding="utf-8"),
        lockfile=LOCKFILE.read_text(encoding="utf-8"),
        toolchain_file=TOOLCHAIN_FILE.read_text(encoding="utf-8"),
    )
    for problem in problems:
        sys.stderr.write(f"{problem}\n")
    if problems or pins_only:
        return 1 if problems else 0
    cargo = shutil.which("cargo")
    if cargo is None or shutil.which("cargo-verus") is None:
        sys.stderr.write(f"put cargo and the cargo-verus of Verus {VERUS_RELEASE} on the path\n")
        return 1
    # A target directory of its own: a plain build of the same crate in target/ marks it fresh, and cargo then skips
    # the proof.
    command = [cargo, "verus", "verify", "-p", GUARDS_PACKAGE, "--target-dir", str(ROOT / "target" / "verus")]
    result = run_fixed(command, cwd=ROOT)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    return 1 if result.returncode else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check from the command line.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments of the command line, without the program name. ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        The exit code of the command.

    """
    return int(app(list(argv) if argv is not None else None))


if __name__ == "__main__":
    sys.exit(main())
