"""Tests for the check that a file, a function or a class stays under its size limit."""

from pathlib import Path

from scripts.architecture.size import (
    FUNCTION_LINES,
    PUBLIC_METHODS_PER_CLASS,
    SOURCE_FILE_LINES,
    Measure,
    exemption_problems,
    lean_measures,
    measure_file,
    native_measures,
    rust_measures,
    size_problems,
)


def _measures(tmp_path: Path, source: str, *, is_test: bool = False) -> dict[str, Measure]:
    path = tmp_path / "module.py"
    path.write_text(source)
    return {measure.key: measure for measure in measure_file(path, "module.py", is_test=is_test)}


def test_a_function_is_measured_from_its_def_line_to_its_last_line(tmp_path: Path) -> None:
    body = "\n".join("    value = 1" for _ in range(FUNCTION_LINES))
    measures = _measures(tmp_path, f"def long():\n{body}\n")
    assert measures["module.py::long"].size == FUNCTION_LINES + 1
    assert measures["module.py::long"].is_over


def test_the_docstring_of_a_function_does_not_count(tmp_path: Path) -> None:
    # a limit that counted documentation would push authors to write less of it
    docstring = '    """Describe.\n\n' + "\n".join("    More." for _ in range(FUNCTION_LINES)) + '\n    """\n'
    measures = _measures(tmp_path, f"def documented():\n{docstring}    return 1\n")
    assert measures["module.py::documented"].size == 2


def test_a_test_file_has_no_limit_on_its_length_but_a_source_file_has_one(tmp_path: Path) -> None:
    # a test is a list of independent cases, so a long list is no sign of a messy module
    source = "x = 1\n" * (SOURCE_FILE_LINES + 1)
    assert "module.py" not in _measures(tmp_path, source, is_test=True)
    assert _measures(tmp_path, source)["module.py"].is_over


def test_a_class_counts_public_and_private_methods_apart_and_skips_dunder_methods(tmp_path: Path) -> None:
    lines = [
        "class A:",
        "    def __init__(self): ...",
        "    def run(self): ...",
        "    def _help(self): ...",
        "    def _more(self): ...",
    ]
    source = "\n".join(lines) + "\n"
    measures = _measures(tmp_path, source)
    assert measures["module.py::A:public"].size == 1
    assert measures["module.py::A:private"].size == 2


def test_two_methods_with_one_name_in_two_classes_have_two_keys(tmp_path: Path) -> None:
    measures = _measures(tmp_path, "class A:\n    def run(self): ...\nclass B:\n    def run(self): ...\n")
    assert {"module.py::A.run", "module.py::B.run"} <= measures.keys()


def test_a_class_over_the_method_limit_is_over(tmp_path: Path) -> None:
    methods = "".join(f"    def method_{number}(self): ...\n" for number in range(PUBLIC_METHODS_PER_CLASS + 1))
    assert _measures(tmp_path, f"class A:\n{methods}")["module.py::A:public"].is_over


def _measure(size: int, limit: int = 10) -> Measure:
    return Measure("module.py", size, limit, "lines")


def test_a_unit_under_its_limit_has_no_problem() -> None:
    assert size_problems([_measure(10)]) == []


def test_a_unit_over_the_limit_fails_with_its_size() -> None:
    [problem] = size_problems([_measure(11)])
    assert "module.py: 11 lines" in problem


def test_the_inline_test_module_of_a_rust_file_does_not_count(tmp_path: Path) -> None:
    path = tmp_path / "lib.rs"
    path.write_text("pub fn kernel() {}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn case() {}\n}\n")
    [measure] = rust_measures(path, "lib.rs")
    assert measure.size == 2


def test_a_rust_file_with_no_test_module_counts_every_line(tmp_path: Path) -> None:
    path = tmp_path / "lib.rs"
    path.write_text("pub fn kernel() {}\n\npub fn other() {}\n")
    assert rust_measures(path, "lib.rs")[0].size == 3


def test_a_lean_declaration_runs_to_its_termination_proof_and_skips_its_docstring(tmp_path: Path) -> None:
    path = tmp_path / "Proof.lean"
    path.write_text(
        "/-- The docstring. -/\n"
        "theorem first (count : Nat) : count = count := by\n"
        "  rfl\n"
        "termination_by count\n"
        "\n"
        "@[simp] private def second : Nat := 1\n"
        "\n"
        "example : True := trivial\n",
    )
    measures = {measure.key: measure.size for measure in lean_measures(path, "Proof.lean")}
    assert measures == {"Proof.lean": 8, "Proof.lean::first": 3, "Proof.lean::second": 1, "Proof.lean::example@8": 1}


def test_the_native_files_skip_vendored_downloaded_and_generated_files(tmp_path: Path) -> None:
    for relative in (
        "rust/kernels/src/lib.rs",
        "proofs/Topic/Model.lean",
        "proofs/vendor/aeneas/Std.lean",
        "proofs/.lake/packages/mathlib/Mathlib.lean",
        "proofs/EBaMlProofs/Kernels/Rust.lean",
    ):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("def kernel : Nat := 1\n")
    keys = [measure.key for measure in native_measures(tmp_path)]
    assert keys == ["rust/kernels/src/lib.rs", "proofs/Topic/Model.lean", "proofs/Topic/Model.lean::kernel"]


def test_an_exempt_file_over_its_limit_has_no_problem() -> None:
    assert exemption_problems([_measure(11)], {"module.py": "a reason"}) == []


def test_an_exempt_file_that_fits_its_limit_must_lose_its_exemption() -> None:
    [problem] = exemption_problems([_measure(10)], {"module.py": "a reason"})
    assert "Remove its FILE_EXEMPTIONS entry" in problem


def test_an_exemption_of_a_file_that_is_not_measured_fails() -> None:
    [problem] = exemption_problems([], {"gone.rs": "a reason"})
    assert "does not measure" in problem
