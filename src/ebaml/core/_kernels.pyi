# Types of the cffi module ebaml.core._kernels, which CMakeLists.txt compiles from native/ebaml_kernels.h.

from collections.abc import Buffer
from typing import Protocol

# A C buffer that cffi made from a Python buffer.
class _Buffer(Protocol): ...

class _FFI(Protocol):
    def from_buffer(self, cdecl: str, python_buffer: Buffer) -> _Buffer: ...

class _Lib(Protocol):
    def ebaml_kernels_start(self) -> int: ...
    def ebaml_kernel_group_starts(
        self,
        scores: _Buffer,
        bin_count: int,
        width: int,
        threshold: float,
        starts: _Buffer,
        capacity: int,
    ) -> int: ...

ffi: _FFI
lib: _Lib
