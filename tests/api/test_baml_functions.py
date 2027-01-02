"""The functions of ``baml_sdk`` that are public API, and the signature of each, against a snapshot for the review.

The generated package is not in git, so a change of a BAML signature shows in no diff. It changes
``baml_functions.json``, and the reviewer sees it there. The snapshot holds the functions of ``baml_src/`` without its
tests, and the fields of the classes and enums. ``baml_sdk`` has an async function and a ``_sync`` twin for each BAML
function, with one signature.
Update the snapshot with ``EBAML_UPDATE_SNAPSHOTS=1 uv run pytest tests/api --no-cov``.
"""

import ast
import os
import re
from pathlib import Path

import attrs
import msgspec
import pytest

from tests.unit.ebaml.conftest import SDK_STUB

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(__file__).parent / "baml_functions.json"
FIX = "review the change, then update the snapshot (see the module docstring)"
FUNCTION: re.Pattern[str] = re.compile(r"^function (\w+)", re.MULTILINE)
CLASS: re.Pattern[str] = re.compile(r"^(?:class|enum) (\w+)", re.MULTILINE)
# The generator adds these parameters to a function. They belong to the BAML runtime, and baml-bridge has an exact pin.
RUNTIME_PARAMETERS = frozenset({"_baml", "on_event"})


@attrs.frozen
class BamlApi:
    """The public functions of ``baml_sdk`` and the classes that they use."""

    functions: dict[str, str]
    classes: dict[str, list[str]]


def declared(pattern: re.Pattern[str]) -> list[str]:
    """List the names that the BAML files declare, without the files of the tests.

    Returns
    -------
    list[str]
        The names, sorted.

    """
    texts = [path.read_text(encoding="utf-8") for path in sorted((ROOT / "baml_src").glob("*.baml"))]
    return sorted(match[1] for text in texts for match in pattern.finditer(text))


def signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Write the parameters and the result of a function of the stub, without the parameters of the runtime.

    Returns
    -------
    str
        The signature, for example ``(provider: str, *, model: str = 'x') -> str``.

    """
    arguments = node.args
    keyword_only = [
        (argument, default)
        for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
        if argument.arg not in RUNTIME_PARAMETERS
    ]
    public = ast.arguments(
        posonlyargs=arguments.posonlyargs,
        args=arguments.args,
        kwonlyargs=[argument for argument, _ in keyword_only],
        kw_defaults=[default for _, default in keyword_only],
        defaults=arguments.defaults,
    )
    result = "None" if node.returns is None else ast.unparse(node.returns)
    return f"({ast.unparse(public)}) -> {result}"


def read_api() -> BamlApi:
    """Read the public API of ``baml_sdk`` from the stub that ``baml generate`` wrote.

    Returns
    -------
    BamlApi
        The signature of each function, and the fields of each class or the members of each enum.

    """
    body = ast.parse(SDK_STUB.read_text(encoding="utf-8")).body
    functions = {node.name: node for node in body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)}
    classes = {node.name: node for node in body if isinstance(node, ast.ClassDef)}
    return BamlApi(
        functions={name: signature(functions[name]) for name in declared(FUNCTION)},
        classes={
            name: [ast.unparse(field) for field in classes[name].body if isinstance(field, ast.AnnAssign | ast.Assign)]
            for name in declared(CLASS)
        },
    )


API: BamlApi = read_api()


def test_the_functions_of_baml_sdk_match_the_snapshot() -> None:
    if os.environ.get("EBAML_UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_bytes(msgspec.json.format(msgspec.json.encode(API), indent=2) + b"\n")
    expected = msgspec.json.decode(SNAPSHOT.read_bytes(), type=BamlApi)
    assert sorted(API.functions) == sorted(expected.functions), f"a BAML function was added or removed: {FIX}"
    assert sorted(API.classes) == sorted(expected.classes), f"a BAML class was added or removed: {FIX}"
    changed = [name for name, text in API.functions.items() if text != expected.functions[name]]
    changed += [name for name, fields in API.classes.items() if fields != expected.classes[name]]
    assert not changed, f"the BAML API of {changed} changed: {FIX}"


@pytest.mark.parametrize("name", sorted(API.functions))
def test_each_function_has_a_sync_twin_with_the_same_signature(name: str) -> None:
    body = ast.parse(SDK_STUB.read_text(encoding="utf-8")).body
    (twin,) = [node for node in body if isinstance(node, ast.FunctionDef) and node.name == f"{name}_sync"]
    assert signature(twin) == API.functions[name]


def test_the_functions_of_the_baml_tests_are_not_public() -> None:
    assert "describe_ebm" in API.functions
    assert "offline_client" not in API.functions


def test_the_members_of_an_enum_are_public() -> None:
    assert len(API.classes["Difficulty"]) > 1
