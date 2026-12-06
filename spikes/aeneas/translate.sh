#!/usr/bin/env bash
# Translate the Rust kernels of core/ to Lean: Charon writes the LLBC of the crate, and Aeneas writes
# lean/KernelsAeneas/RustK1.lean from it. CHARON and AENEAS name the two programs (the fork of Aeneas at the commit of
# lean/lakefile.toml, and the Charon of its charon-pin).
set -euo pipefail
spike="$(cd "$(dirname "$0")" && pwd)"
llbc_directory="$(mktemp -d)"
(cd "$spike/core" && "${CHARON:-charon}" cargo --preset=aeneas --dest-file "$llbc_directory/RustK1.llbc")
"${AENEAS:-aeneas}" -backend lean -loops-to-rec -dest "$spike/lean/KernelsAeneas" "$llbc_directory/RustK1.llbc"
