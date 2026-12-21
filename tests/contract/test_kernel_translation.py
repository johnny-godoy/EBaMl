"""The crossings between the Rust kernels, their Lean translation, the proofs and the Python binding.

A kernel crosses three boundaries. The crate ``rust/kernels`` defines it, and Charon and Aeneas translate it to
``proofs/EBaMlProofs/Kernels/Rust.lean``. A refinement theorem ``<kernel>_spec`` in ``proofs/EBaMlProofs/Kernels/``
links the translation to the Lean kernel, and the axiom check prints its axioms. The crate ``rust/binding`` exposes the
kernel to Python, and ``ebaml.core.kernels`` or ``ebaml.core.model_kernels`` calls it. Each test reads both sides of
one boundary from its source of truth. The workflow ``proofs.yml`` runs the translation again and checks that
``Rust.lean`` is the current one.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNELS_CRATE = ROOT / "rust" / "kernels" / "src" / "lib.rs"
BINDING_CRATE = ROOT / "rust" / "binding" / "src" / "lib.rs"
PROOFS = ROOT / "proofs" / "EBaMlProofs" / "Kernels"
TRANSLATION = PROOFS / "Rust.lean"
STUB = ROOT / "src" / "ebaml" / "core" / "_kernels.pyi"
# the Python modules that call the compiled module: the searches, the covering problems and the linear model
CORE = ROOT / "src" / "ebaml" / "core"
BINDINGS = (CORE / "kernels.py", CORE / "cover_kernels.py", CORE / "model_kernels.py")
# The kernels that Python calls. A new kernel needs a row here, so that a reviewer sees each new crossing.
CALLED = frozenset({
    "alternative_gains",
    "centre_scores",
    "cost_bound",
    "cover_check",
    "cover_status",
    "exclude_bins",
    "gain_table",
    "group_starts",
    "margin_view",
    "picked",
    "prune_cover",
    "reduce_cover",
    "robust_scores",
    "scaled_needs",
    "scaled_rows",
    "smallest_margin",
    "threshold_search",
})
# the classes of the binding that the Python wrapper builds; they hold inputs and do no arithmetic
CONSTRUCTED = frozenset({"Features"})
_PUBLIC_FUNCTION = re.compile(r"^pub (?:const )?fn (\w+)\(", re.MULTILINE)
_PYFUNCTION = re.compile(r"#\[pyfunction\]\s*(?:#\[pyo3\([^\]]*\)\]\s*)?(?:const\s+)?fn (\w+)(?:<[^>]*>)?\(")
_KERNEL_CALL = re.compile(r"ebaml_kernels::(\w+)\(")
_PYCLASS = re.compile(r"#\[pyclass(?:\([^)]*\))?\]\s*struct (\w+)")


def _lean_definitions() -> set[str]:
    """Read the names of the definitions of the Lean translation.

    Returns
    -------
    set[str]
        The name of each ``def`` of ``Rust.lean``.

    """
    return set(re.findall(r"^def (\w+)", TRANSLATION.read_text(encoding="utf-8"), re.MULTILINE))


def _proof_text() -> str:
    """Read the Lean files of the refinement proofs, without the translation.

    Returns
    -------
    str
        The text of each Lean file of ``proofs/EBaMlProofs/Kernels/`` but ``Rust.lean``.

    """
    return "\n".join(path.read_text(encoding="utf-8") for path in sorted(PROOFS.glob("*.lean")) if path != TRANSLATION)


def _attribute_calls(path: Path, owner: str) -> set[str]:
    """Read the names of the attributes of ``owner`` that the module at ``path`` calls.

    Returns
    -------
    set[str]
        The name of each called attribute.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == owner
    }


def test_each_public_function_of_the_kernels_has_a_lean_translation() -> None:
    public_functions = set(_PUBLIC_FUNCTION.findall(KERNELS_CRATE.read_text(encoding="utf-8")))
    assert public_functions
    assert public_functions <= _lean_definitions()


def test_each_kernel_that_the_binding_calls_has_a_refinement_theorem_with_checked_axioms() -> None:
    called = set(_KERNEL_CALL.findall(BINDING_CRATE.read_text(encoding="utf-8")))
    proofs = _proof_text()
    for kernel in called:
        assert re.search(rf"^theorem {kernel}_spec\b", proofs, re.MULTILINE), kernel
        assert re.search(rf"^#print axioms [\w.]+\.{kernel}_spec$", proofs, re.MULTILINE), kernel


def test_the_binding_exposes_the_kernels_that_it_calls_and_nothing_else() -> None:
    binding = BINDING_CRATE.read_text(encoding="utf-8")
    assert set(_PYFUNCTION.findall(binding)) == set(_KERNEL_CALL.findall(binding)) == CALLED
    assert set(_PYCLASS.findall(binding)) == CONSTRUCTED


def test_the_stub_types_each_function_of_the_binding() -> None:
    stub = ast.parse(STUB.read_text(encoding="utf-8"))
    assert {node.name for node in stub.body if isinstance(node, ast.FunctionDef)} == CALLED
    assert {node.name for node in stub.body if isinstance(node, ast.ClassDef)} == CONSTRUCTED


def test_the_python_binding_calls_only_the_functions_of_the_compiled_module() -> None:
    calls = set().union(*(_attribute_calls(binding, "_kernels") for binding in BINDINGS))
    assert calls == CALLED | CONSTRUCTED
