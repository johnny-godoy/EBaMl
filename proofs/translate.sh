#!/usr/bin/env bash
# Translate the kernels of rust/kernels to Lean. Charon writes the LLBC of the crate, and Aeneas writes
# proofs/EBaMlProofs/Kernels/Rust.lean from it. CHARON and AENEAS name the two programs: the Aeneas of the commit that
# proofs/lakefile.toml requires, and the Charon of its charon-pin. The workflow proofs.yml builds both with Nix, runs
# this script, and fails if the committed file differs.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
llbc_directory="$(mktemp -d)"
trap 'rm -rf "$llbc_directory"' EXIT
(cd "$root/rust/kernels" && "${CHARON:-charon}" cargo --preset=aeneas --dest-file "$llbc_directory/Rust.llbc")
"${AENEAS:-aeneas}" -backend lean -loops-to-rec -dest "$root/proofs/EBaMlProofs/Kernels" "$llbc_directory/Rust.llbc"
