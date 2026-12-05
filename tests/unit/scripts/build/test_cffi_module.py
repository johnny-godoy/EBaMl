"""Tests of the script that writes the C source of the cffi module."""

from pathlib import Path

from scripts.build import cffi_module


def test_the_written_source_names_the_module_and_includes_the_shim(tmp_path: Path) -> None:
    output = tmp_path / "_kernels.c"
    cffi_module.main([str(output)])
    source = output.read_text(encoding="utf-8")
    assert '#include "ebaml_kernels.h"' in source
    assert "PyInit__kernels" in source


def test_the_written_source_wraps_each_function_of_the_cdef(tmp_path: Path) -> None:
    output = tmp_path / "_kernels.c"
    cffi_module.main([str(output)])
    source = output.read_text(encoding="utf-8")
    assert "_cffi_f_ebaml_kernels_start" in source
    assert "_cffi_f_ebaml_kernel_group_starts" in source
