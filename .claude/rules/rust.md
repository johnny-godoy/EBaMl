# Rust code

The Python code has ruff with every rule, a formatter, size limits and a written reason for each ignore. The Rust code
of `rust/` gets the same bar from rustfmt, clippy and rustdoc, so a reviewer reads the same kind of code in each
language. The crates are small and proved (Verus, Aeneas), so a lint that the proofs make useless gets a reason, not a
change of the code.

## The tools

| Tool | Config | What it checks | Where it runs |
| --- | --- | --- | --- |
| rustfmt | `rustfmt.toml` | The format, at 120 columns, as ruff formats the Python code. | The `cargo-fmt` hook of prek. |
| clippy | `[workspace.lints]` of `Cargo.toml`, `clippy.toml` | The groups `all`, `pedantic`, `nursery` and `cargo`, and a set of `restriction` lints: no `unwrap`, `expect`, `panic` or index that can panic, no `as` cast, no unchecked arithmetic, no `#[allow]`, a doc comment on each item. | The `cargo-clippy` hook of prek, with `-D warnings`. |
| rustc | `[workspace.lints.rust]` of `Cargo.toml` | `unsafe_code` is forbidden, and each public item has docs. | Each build. |
| rustdoc | `RUSTDOCFLAGS="-D warnings"` | Each link and code block of a doc comment. | The gate `cargo test + doc` of `ci.yml`. |
| cargo test | The `#[cfg(test)]` module of each crate | The behavior of each kernel on samples. | The gate `cargo test + doc` of `ci.yml`. |
| Size check | `scripts/architecture/size.py` | A source file of at most 800 lines before its test module. Clippy limits a function to 100 lines (`too-many-lines-threshold`). | The `check-size` hook. |
| Line check | `scripts/architecture/line_length.py` | A comment or a string that rustfmt cannot wrap stays inside 120 characters. | The `check-line-length` hook. |
| Ignore check | `scripts/ignores/native.py` | Each `expect` has a reason, and no lint repeats beyond the limit of `prek-and-ignores.md`. | The `check-native-ignores` hook. |

Each crate takes the lints with `[lints] workspace = true` in its `Cargo.toml`. Give a new crate the same two lines.

## Write the code

- Return a `Result` or an `Option` for an input that the function cannot use. Do not `unwrap`, `expect` or `panic`.
  The Verus crate `rust/guards` holds the checks that the theorems need (`verification.md`).
- Convert a number with `From` or `TryFrom`, not with `as`. A failed conversion is an error for the caller.
- Mark a function `#[must_use]` when its result is its only effect, and `const fn` when clippy asks for it.
- Write a doc comment on each item, private items too. Put a short first paragraph, and a section `# Errors` for a
  function that returns a `Result`.
- Give each name a meaning (`naming.md`). `clippy.toml` bans one-letter names and the names that `naming.md` bans.

## Silence a lint

A lint is a finding, the same as a ruff rule. Fix the code first.

- If the lint must stay off, write `#[expect(clippy::<lint>, reason = "<why the code cannot change>")]` on the item. An
  `expect` fails when the lint no longer fires, so the workaround goes away with its cause. Clippy rejects `#[allow]`
  and an `expect` with no reason.
- If the cause covers a whole crate, put one `#![expect(...)]` at the top of the crate. The kernels of `rust/kernels`
  do so for indexing and arithmetic, because the refinement theorems prove each index and each sum.
- A key of `clippy.toml` or a lint at level `allow` in `Cargo.toml` needs a `# reason:` block directly above it.

## Keep the proofs true

- `proofs/EBaMlProofs/Kernels/Rust.lean` records the line span of each kernel in `rust/kernels/src/lib.rs`. A change
  of that file, a format change too, changes the spans. Run `proofs/translate.sh` (`CLAUDE.md`) and commit the result
  with the change. The job `rust translation` of `proofs.yml` fails on a stale file.
- After a change of `rust/guards`, run `uv run python -m scripts.verification.verus`, also for a change of a doc
  comment or an attribute only.

## Check

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
```

`prek run --all-files` runs the first two.

## The toolchain

`rust-toolchain.toml` pins one Rust release, with its clippy and rustfmt. Each new stable release adds lints and
changes others, so an unpinned clippy finds new errors in code that did not change, and a fix for one release can fail
on the next. With the pin, every machine and every CI job gets the same findings. rustup reads the file and installs the
release at the first `cargo` command.

- The pin is the toolchain of the Verus release, `RUST_TOOLCHAIN` of `scripts/verification/verus.py`, so Verus reads the
  code that the build reads. The `check-verus-pins` hook fails if the two differ.
- Move the pin with the Verus release (`verification.md`). Then fix each new finding of clippy in the same pull request.
- The sdist does not contain the file, so an install from the sdist builds with the toolchain of the user.
