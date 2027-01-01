# Vendored Aeneas Lean library

This directory holds 273 files of the Lean library of [Aeneas](https://github.com/AeneasVerif/aeneas), from the
branch `conjure` of the fork [michaeljancsy/aeneas](https://github.com/michaeljancsy/aeneas), at the commit in
`COMMIT`, under the Apache License 2.0 (`LICENSE.md`). The fork models the Rust type `f64` as the Lean type `Float`.
Upstream Aeneas has no float model. The files are in the directory `backends/lean` of the fork.

`proofs/EBaMlProofs/Kernels/Rust.lean`, the Aeneas translation of `rust/kernels`, imports `Aeneas`. The files are the
import closure of `Aeneas.lean`, and they are the same as the files of the fork at the commit. `proofs/lakefile.toml`
builds them as the libraries `Aeneas` and `AeneasMeta`, with the option of the fork that turns off the linter
`dupNamespace`.

The translation itself needs the Aeneas program of the same commit. The job `rust translation` of
`.github/workflows/proofs.yml` reads `COMMIT`, builds that program with Nix, and runs `proofs/vendor/check.sh`, which
checks that each file of this directory is the same as the file of the fork at that commit.

To update the files:

1. Write the new commit in `COMMIT`.
2. Copy the import closure of `backends/lean/Aeneas.lean` at that commit into this directory, and delete the files
   that are no longer in it.
3. Run `proofs/translate.sh` with the Aeneas program of that commit, then run `lake build` in `proofs/`.
