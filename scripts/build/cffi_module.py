"""Write the C source of the cffi module ``ebaml.core._kernels`` (API mode).

The cdef is ``native/ebaml_kernels.h``, the header of the C shim. CMake compiles the written source with the shim and
the Lean libraries, so this script only writes C and compiles nothing.

Usage: ``python scripts/build/cffi_module.py <output.c>``.
"""

import sys
from pathlib import Path

import cffi

HEADER = Path(__file__).resolve().parents[2] / "native" / "ebaml_kernels.h"


def build_ffi() -> cffi.FFI:
    """Declare the shim to cffi.

    Returns
    -------
    cffi.FFI
        The declarations of ``ebaml_kernels.h``, with the module name and the include of the header.

    """
    ffi = cffi.FFI()
    ffi.cdef(HEADER.read_text(encoding="utf-8"))
    ffi.set_source("ebaml.core._kernels", '#include "ebaml_kernels.h"', py_limited_api=True)
    return ffi


def main(argv: list[str]) -> None:
    """Write the C source to the path in ``argv``.

    Parameters
    ----------
    argv: list[str]
        The arguments of the command line, without the program name: the path of the C file to write.

    """
    (output,) = argv
    build_ffi().emit_c_code(output)


if __name__ == "__main__":
    main(sys.argv[1:])
