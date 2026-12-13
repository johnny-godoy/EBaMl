# Verification of the implementation

The Lean proofs (`proofs.md`) cover the mathematics of each algorithm and the Rust kernels. Code around them can
break a promise that no test finds: a check of the inputs that accepts one input too many, an index that overflows, a
loop that does not end. Verus proves contracts of Rust code, and Nagini proves contracts of Python code. Use them for
the invariants, the safety and the refinement of the code itself. `docs/implementation-verification.md` says what each
one proves.

## When to add a contract

- A check that establishes a hypothesis of a Lean theorem (a length, a bound, an order) needs a Verus contract that
  says the check is exact. Put it in `rust/guards`, and call it from `rust/binding`. A check in the binding alone is
  unproved, so the theorem has a gap at its first step.
- Index arithmetic on flat arrays in Rust (`row * width + column`) belongs in `rust/guards`, with a contract that each
  value lands at its place and that no index overflows.
- A Python function that keeps a state invariant (a position inside a history, a count inside a range) gets Nagini
  contracts if it fits the subset of Nagini. Split the integer and list logic out of a class into a small module, as
  `ebaml.edit.head_positions` does.
- Code with NumPy, attrs, `Sequence` hints or string slices does not fit Nagini 1.3.1. Use a unit test with
  `hypothesis` for it instead, and do not bend the code to fit the tool.

## Write the contracts

- **Nagini.** Write each contract in a comment line that starts with `# @`, after the docstring for the function and
  at the start of the body for a loop. Python skips the line, so the package never imports Nagini. Do not put a
  contract in a real statement: `Result()` is `None` at run time, so a contract that Python runs fails.
- Give each loop `# @ Invariant(MustTerminate(<measure>))`. A `Decreases` is for a function, not for a loop.
- Take a `list`, not a `Sequence`, and write the reason in a comment above the `def` (`types.md`).
- **Verus.** Write the code inside `verus!`. Give no function a precondition (`requires`), because the binding that
  calls it is not verified: return an error or `None` for an input that the function cannot use.
- Call a lemma of `vstd` by its full path inside a `proof` block. A normal build erases proof code, so a `use` of a
  lemma fails there.
- Mark a trigger with `#[trigger]` when Verus warns that it chose one with low confidence.
- Keep the Verus release, `vstd` in `rust/guards/Cargo.toml`, `Cargo.lock` and `rust-toolchain.toml` equal. Change the
  four in one commit, with `VERUS_RELEASE`, `VSTD_VERSION` and `RUST_TOOLCHAIN` of `scripts/verification/verus.py`. The `vstd` version
  of a release is in `source/cargo-verus/toolchain-manifests/` of the Verus repository.

## Check

1. Run `uv run --only-group nagini python -m scripts.verification.nagini` and
   `uv run python -m scripts.verification.verus`. CI runs both in `verification.yml`.
2. Prove each new contract: break the code (`<=` to `<`, a dropped condition), watch the verifier fail, and restore the
   code (`bug-fixes.md`).
3. Add a unit test that checks the same contract on samples. Mutation testing reads the tests, not the proofs.
4. If the network blocks the download of Verus or Nagini, read the environment documentation, report the blocked host,
   and say which check you could not run. Do not report a proof that did not run.
