# Spike: the kernels in Rust, with proofs through Aeneas

This spike checks if Rust and Aeneas can replace the compiled Lean runtime of milestone 0.18.0
(`docs/plans/lean-kernels.md`). The kernel stays proved in Lean. Only the code that runs changes: it is Rust, and a
Lean theorem says that the Lean translation of the Rust code equals the Lean kernel.

## The result for kernel K1

| Question | Result |
| --- | --- |
| Can Aeneas translate Rust code with `f64`? | Yes, with the fork `michaeljancsy/aeneas` (branch `conjure`). Upstream Aeneas has no float model: it rejects float literals and its Lean library has no `f64` type. The fork maps Rust `f64` to the Lean `Float`, which is the type of our kernels and of the float bridge. |
| Does the fork use our Lean version? | Yes. It pins Lean `v4.35.0` and the same Mathlib commit as `proofs/`, so the spike imports `ebaml_proofs` directly. |
| Is the translation readable? | Yes. `lean/KernelsAeneas/RustK1.lean` has one Lean function for each Rust function and each loop, with a `Result` for each operation that can fail (overflow, index out of bounds, a failed `Vec.push`). |
| Can we prove the refinement? | Yes. `group_starts_spec` in `lean/KernelsAeneas/Refinement.lean` says that the Rust `group_starts` does not fail when the slice holds `bin_count * width` scores, and that it returns `groupStarts (rowsClose threshold)` of the rows. The proof has about 100 lines. Aeneas's arithmetic tactic proves the overflow checks with no help. |
| Do our theorems hold for the Rust code? | Yes. `rust_float_groups` in `lean/KernelsAeneas/Groups.lean` applies `float_groups` of `GraphSimplification` to the output of the Rust code. |
| Axioms | `propext`, `Classical.choice` and `Quot.sound` only (`lean/KernelsAeneas/Axioms.lean`). |
| Do the two kernels agree? | Yes, on 200 random graphs with NaN, infinities and signed zeros (`python/spike_tests/test_differential.py`). |
| Does the wheel build? | Yes, on the five platforms of `wheels.yml`, Windows included (`aeneas-spike.yml`). Each wheel is `cp312-abi3` and gives the expected groups on Python 3.12 and 3.14. The tags are `manylinux_2_34_x86_64`, `manylinux_2_34_aarch64`, `macosx_11_0_arm64`, `macosx_10_12_x86_64` and `win_amd64`. A build in a manylinux2014 container gives `manylinux_2_17`. maturin builds a wheel in 18 seconds. |

## What changes in the trusted base

Each route trusts some code that no proof covers.

| Part | Lean runtime (current) | Rust and Aeneas (spike) |
| --- | --- | --- |
| From the proved code to machine code | The Lean compiler (Lean to C), the Lean runtime and the C compiler | Charon (Rust MIR to LLBC), Aeneas (LLBC to Lean), and rustc with LLVM |
| Float operations | Lean `Float` is opaque in the kernel. It runs as a C `double`. | The fork says that each Rust `f64` operation is the Lean `Float` operation. Both are IEEE 754 binary64, and rustc does not contract or reorder float operations. |
| The binding to Python | cffi shim in C | PyO3 binding in Rust |
| Dependencies | Lean runtime sources at the pinned toolchain | An unmerged fork of Aeneas, pinned to one commit |

The translation of Aeneas has a published soundness argument for its core, but the tool itself is not proved. The
Lean compiler is not proved either. So neither route has a fully proved path from the theorem to the machine code.

## What the spike removes

- The PIC rebuild of the Lean runtime in `CMakeLists.txt`, the cffi shim and the `LEAN_EMSCRIPTEN` and glibc 2.29
  workarounds.
- The macOS 11.0 deployment target, which the runtime needs for `std::atomic::wait`.
- The Windows blocker: MSVC compiles Rust extensions, and the platform is standard for PyO3.
- elan in the wheel build. Lean is needed only to check the proofs, not to build the package.

## Risks

1. **The fork.** The float model lives in an unmerged fork. If upstream Aeneas takes a different float design, the
   proofs must follow it. Before the switch, ask upstream about the status of the float work, and vendor the fork's
   Lean files if it stays unmerged.
2. **Two toolchains in CI.** The translation job needs Charon and Aeneas (from Nix) and Lean. The wheel build needs
   only Rust. The translation job checks that the committed Lean file matches the Rust code.
3. **The subset of Rust.** Aeneas accepts loops, slices, `Vec` and simple control flow. It rejects some forms, for
   example a `return` inside nested loops. The kernels K2 to K10 are loops over arrays, so they fit, but each kernel
   must be written for Aeneas.
4. **The refinement proofs.** Each kernel needs a proof like `group_starts_spec`. K1 took about 100 lines. The gap
   conditions of K3 to K10 are proved on the Lean side, so they do not depend on the route.

## Reproduce

1. Build Charon at the commit of the fork's `charon-pin` (`cargo build --release` in `charon/charon`, after
   `git submodule update --init`).
2. Build the fork of Aeneas with OCaml 5.3 (`opam install ./src --deps-only`, then `make build-dev`).
3. Translate the Rust code: `CHARON=<charon> AENEAS=<aeneas> spikes/aeneas/translate.sh`.
4. Check the proofs: `cd spikes/aeneas/lean && lake exe cache get && lake build`.
5. Build the wheel: `cd spikes/aeneas/python && uvx maturin build --release`.
6. Compare the kernels: `uv run --with <wheel> pytest spikes/aeneas/python/spike_tests --no-cov`.
