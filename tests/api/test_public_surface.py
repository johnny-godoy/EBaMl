"""The names that ``ebaml`` exports, and the signature of each, against a snapshot that the maintainer reviews.

A change to the public API changes ``public_api.json``. The reviewer sees the change in the diff of that file, and
``scripts/release/api_breaks.py`` asks for a MAJOR version when the change breaks a user.
Update the snapshot with ``EBAML_UPDATE_SNAPSHOTS=1 uv run pytest tests/api --no-cov``.
"""

import enum
import inspect
import os
import re
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypeAliasType

import attrs
import msgspec
import pytest

import ebaml

SNAPSHOT = Path(__file__).parent / "public_api.json"

# the repr of a default value that is an object or a function holds its address, which changes in each process. Windows
# writes it in upper case.
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
# Each supported Python version must give one text. The standard library moves a class into a private module in some
# versions (``pathlib.Path`` is ``pathlib._local.Path`` in 3.13), and ``typing`` writes ``Union[E, str]`` before 3.14
# and ``E | str`` from 3.14. 3.15 writes a type alias with its module (``ebaml.core.custom_types.ClassLabel``), and
# the versions before it write its name only. So the snapshot writes the public module, the ``|`` form and the name of
# an alias.
_PRIVATE_MODULES = re.compile(r"\bpathlib\._local\.")
_UNION = "Union["
_DOTTED_NAME = re.compile(r"\b((?:[A-Za-z_]\w*\.)+)([A-Za-z_]\w*)\b")


def _alias_name(match: re.Match[str]) -> str:
    # a hint names a module that ebaml has loaded, so the lookup reads sys.modules and imports nothing
    module_name, name = match.group(1).rstrip("."), match.group(2)
    target = getattr(sys.modules.get(module_name), name, None)
    return name if isinstance(target, TypeAliasType) else match.group(0)


def _union_as_operator(text: str) -> str:
    start = text.find(_UNION)
    if start == -1:
        return text
    depth, member_start = 1, start + len(_UNION)
    members: list[str] = []
    for position, character in enumerate(text[member_start:], start=member_start):
        if character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
        if depth == 0 or (depth == 1 and character == ","):
            members.append(text[member_start:position].strip())
            member_start = position + 1
        if depth == 0:
            union = " | ".join(_union_as_operator(member) for member in members)
            return text[:start] + union + _union_as_operator(text[position + 1 :])
    return text


def _public_text(text: str) -> str:
    return _union_as_operator(_DOTTED_NAME.sub(_alias_name, _PRIVATE_MODULES.sub("pathlib.", text)))


def _signature(target: Callable[..., object]) -> str | None:
    try:
        return _public_text(_ADDRESS.sub("", str(inspect.signature(target))))
    except (TypeError, ValueError):
        return None


def _bases(target: type) -> list[str]:
    return [base.__name__ for base in target.__mro__[1:] if base.__module__.startswith(("ebaml", "builtins"))]


def describe(name: str, target: object) -> dict[str, object]:
    """Describe one public name: its kind, and the facts that a user of the name depends on.

    Parameters
    ----------
    name: str
        The exported name.
    target: object
        The object that the name stands for.

    Returns
    -------
    dict[str, object]
        The kind, and for a class its bases, its fields or members, and for a callable its signature.

    """
    if inspect.isclass(target):
        entry: dict[str, object] = {"kind": "class", "bases": _bases(target)}
        if issubclass(target, enum.Enum):
            entry["kind"] = "enum"
            entry["members"] = [member.name for member in target]
        if attrs.has(target):
            # a private field is not public API, and the type of a lock holds an address that changes in each run
            entry["fields"] = [
                _public_text(f"{field.name}: {field.type}")
                for field in attrs.fields(target)
                if not field.name.startswith("_")
            ]
        if issubclass(target, BaseException):
            entry["kind"] = "exception"
        entry["signature"] = _signature(target)
        return entry
    if callable(target):
        return {"kind": "function", "signature": _signature(target)}
    return {"kind": type(target).__name__, "name": name}


def public_api() -> Mapping[str, dict[str, object]]:
    """Describe every name in ``ebaml.__all__``, sorted by name.

    Returns
    -------
    Mapping[str, dict[str, object]]
        The description of each name.

    """
    return {name: describe(name, getattr(ebaml, name)) for name in sorted(ebaml.__all__)}


def _current() -> bytes:
    return msgspec.json.format(msgspec.json.encode(public_api(), order="sorted"), indent=2) + b"\n"


def test_the_public_surface_matches_the_snapshot() -> None:
    if os.environ.get("EBAML_UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_bytes(_current())
    expected = msgspec.json.decode(SNAPSHOT.read_bytes())
    current = msgspec.json.decode(_current())
    assert sorted(current) == sorted(expected), "an exported name was added or removed"
    changed = [name for name in current if current[name] != expected[name]]
    assert not changed, f"the API of {changed} changed: review it, then update the snapshot (see the module docstring)"


def test_the_description_of_a_class_leaves_out_its_private_fields() -> None:
    @attrs.define
    class Locked:
        size: int
        _lock: threading.RLock = attrs.field(init=False, factory=threading.RLock)

    assert describe("Locked", Locked)["fields"] == ["size: <class 'int'>"]


@pytest.mark.parametrize("address", ["0x7f3b5c0a", "0x0000020F6C1BAD40"])
def test_the_description_leaves_out_an_address_in_the_form_of_each_system(address: str) -> None:
    # the snapshot failed on Windows, which writes the address in upper case
    assert _ADDRESS.sub("", f"<function solve at {address}>") == "<function solve>"


def test_all_has_no_duplicate() -> None:
    assert len(set(ebaml.__all__)) == len(ebaml.__all__)


def test_no_exported_name_is_private_except_the_version() -> None:
    assert [name for name in ebaml.__all__ if name.startswith("_")] == ["__version__"]


def test_the_version_follows_semantic_versioning() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[-+.][0-9A-Za-z.-]+)?", ebaml.__version__)


def test_every_public_function_and_class_has_a_docstring() -> None:
    missing = [
        name
        for name in ebaml.__all__
        if (inspect.isclass(getattr(ebaml, name)) or inspect.isfunction(getattr(ebaml, name)))
        and not inspect.getdoc(getattr(ebaml, name))
    ]
    assert not missing, f"public names without a docstring: {missing}"


def test_every_public_function_has_a_numpy_style_parameters_section() -> None:
    functions = [
        name
        for name in ebaml.__all__
        if inspect.isfunction(getattr(ebaml, name)) and inspect.signature(getattr(ebaml, name)).parameters
    ]
    missing = [name for name in functions if "Parameters\n" not in (inspect.getdoc(getattr(ebaml, name)) or "")]
    assert not missing, f"public functions with parameters and no Parameters section: {missing}"


def test_every_function_of_the_public_api_is_fully_annotated() -> None:
    bare: list[str] = []
    for name in ebaml.__all__:
        target = getattr(ebaml, name)
        if not inspect.isfunction(target):
            continue
        signature = inspect.signature(target)
        if signature.return_annotation is inspect.Signature.empty or any(
            parameter.annotation is inspect.Parameter.empty for parameter in signature.parameters.values()
        ):
            bare.append(name)
    assert not bare, f"public functions with a missing annotation: {bare}"


def test_the_exported_names_come_from_modules_of_ebaml() -> None:
    foreign = [
        name
        for name in ebaml.__all__
        if (module := getattr(getattr(ebaml, name), "__module__", "ebaml")) and not module.startswith("ebaml")
    ]
    assert not foreign, f"exports that another package defines: {foreign}"


@pytest.mark.parametrize(
    "module",
    ["ebaml.mcp", "ebaml.llm", "ebaml.local", "ebaml.edit", "ebaml.graphs", "ebaml.core"],
)
def test_each_layer_package_has_a_docstring(module: str) -> None:
    assert inspect.getdoc(__import__(module, fromlist=["_"]))


def _llm_functions() -> list[str]:
    """List the public functions that call an LLM in the sync form: the exported functions of the sync driver.

    Returns
    -------
    list[str]
        The names.

    """
    from ebaml.llm import descriptors  # ruff: ignore[import-outside-top-level] -- the import runs baml generate when the SDK is missing

    return [name for name in ebaml.__all__ if inspect.isfunction(getattr(descriptors, name, None))]


def test_the_public_functions_that_call_an_llm_are_found() -> None:
    assert set(_llm_functions()) == {
        "describe_ebm",
        "describe_graph",
        "describe_pair_graph",
        "explain_instance",
        "propose_difficulties",
    }


@pytest.mark.parametrize("name", _llm_functions())
def test_each_public_function_that_calls_an_llm_has_an_async_twin_with_the_same_signature(name: str) -> None:
    sync_form, async_form = getattr(ebaml, name), getattr(ebaml, f"{name}_async", None)
    assert inspect.iscoroutinefunction(async_form), f"ebaml exports no async function {name}_async"
    assert inspect.signature(sync_form) == inspect.signature(async_form)
