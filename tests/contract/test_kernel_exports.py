"""The crossings between the Lean kernels, the C shim, the cdef of cffi and the Python binding, read from the sources.

A kernel crosses three boundaries: Lean exports a C symbol (``@[export name]`` in ``proofs/kernels``), the shim
``native/ebaml_kernels.c`` declares and calls it, and the cdef ``native/ebaml_kernels.h`` gives Python one function of
the shim, which ``ebaml.core.lean_kernels`` calls. Each test reads both sides of one boundary from its source of truth.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "proofs" / "kernels"
SHIM = ROOT / "native" / "ebaml_kernels.c"
CDEF = ROOT / "native" / "ebaml_kernels.h"
STUB = ROOT / "src" / "ebaml" / "core" / "_kernels.pyi"
BINDING = ROOT / "src" / "ebaml" / "core" / "lean_kernels.py"
# The functions of the shim that Python calls. A new kernel needs a row here, so that a reviewer sees each new crossing.
CALLED = frozenset({"ebaml_kernels_start", "ebaml_kernel_group_starts"})
# The C type of each Lean type that an export takes, as the Lean compiler writes it.
C_TYPE_OF_LEAN = {"Float": "double", "USize": "size_t", "FloatArray": "lean_object *", "Array": "lean_object *"}
_EXPORT = re.compile(r"@\[export (\w+)\]\s*def \w+((?:\s*\([^)]*\))*)\s*:\s*([^:=]+?)\s*:=", re.DOTALL)
_BINDER = re.compile(r"\(([^:()]+):\s*([^()]+?)\)")
_C_DECLARATION = re.compile(r"^(lean_object \*|int64_t |int )(\w+)\(([^)]*)\);", re.MULTILINE)


def _lean_exports() -> dict[str, list[str]]:
    """Read each export of the kernel library with the C types of its parameters.

    Returns
    -------
    dict[str, list[str]]
        The C type of each parameter of each export, by the name of the symbol.

    """
    exports: dict[str, list[str]] = {}
    for path in sorted(KERNELS.rglob("*.lean")):
        if ".lake" in path.parts:
            continue
        for name, binders, _ in _EXPORT.findall(path.read_text(encoding="utf-8")):
            exports[name] = [
                C_TYPE_OF_LEAN[lean_type.split()[0]]
                for names, lean_type in _BINDER.findall(binders)
                for _ in names.split()
            ]
    return exports


def _declarations(path: Path) -> dict[str, list[str]]:
    """Read the C function declarations of a file, one per line.

    Returns
    -------
    dict[str, list[str]]
        The C type of each parameter of each function, by its name.

    """
    declarations: dict[str, list[str]] = {}
    for _, name, parameters in _C_DECLARATION.findall(path.read_text(encoding="utf-8")):
        types = [
            re.sub(r"\s*\b\w+$", "", parameter.strip()).replace("const ", "") for parameter in parameters.split(",")
        ]
        declarations[name] = [] if types == ["void"] else [re.sub(r"\s+\*", " *", kind) for kind in types]
    return declarations


def _cdef_functions() -> set[str]:
    text = re.sub(r"/\*.*?\*/", "", CDEF.read_text(encoding="utf-8"), flags=re.DOTALL)
    return set(re.findall(r"\b(\w+)\(", text))


def test_the_shim_declares_each_export_of_the_kernels_with_its_c_types() -> None:
    exports = _lean_exports()
    declarations = _declarations(SHIM)
    assert exports
    assert {name: declarations.get(name) for name in exports} == exports


def test_the_cdef_declares_the_functions_that_python_calls() -> None:
    assert _cdef_functions() == CALLED


@pytest.mark.parametrize("name", sorted(CALLED))
def test_the_shim_defines_each_function_of_the_cdef(name: str) -> None:
    assert re.search(rf"^\w[\w ]*\b{name}\(", SHIM.read_text(encoding="utf-8"), re.MULTILINE)


def test_the_stub_types_each_function_of_the_cdef() -> None:
    tree = ast.parse(STUB.read_bytes())
    methods = {
        node.name
        for statement in tree.body
        if isinstance(statement, ast.ClassDef) and statement.name == "_Lib"
        for node in statement.body
        if isinstance(node, ast.FunctionDef)
    }
    assert methods == CALLED


def test_the_binding_calls_each_function_of_the_cdef() -> None:
    called = set(re.findall(r"_kernels\.lib\.(\w+)\(", BINDING.read_text(encoding="utf-8")))
    assert called == CALLED


def test_the_kernels_and_the_proofs_pin_one_lean_release() -> None:
    kernels = (KERNELS / "lean-toolchain").read_text(encoding="utf-8")
    proofs = (ROOT / "proofs" / "lean-toolchain").read_text(encoding="utf-8")
    assert kernels == proofs
