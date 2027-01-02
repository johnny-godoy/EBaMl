---
description: Install EBaMl from PyPI or from a source checkout, set the API key of your LLM provider and check the setup.
---

# Setup

## Requirements

- Python 3.12, 3.13, 3.14 or 3.15.
- One of the platforms that has a wheel: Linux on x86-64 or arm64 (glibc 2.34 or later), macOS on arm64 or x86-64, or
  Windows on x86-64. Each wheel holds the compiled Rust kernels. CI tests each platform with each Python version
  (see [Compatibility](releasing.md#compatibility)).
- Python 3.15 on Linux arm64 does not work, because OR-Tools has no wheel for it. Use Python 3.14 or earlier there.
- A package installer such as [pip](https://pip.pypa.io) or [uv](https://docs.astral.sh/uv/getting-started/installation/).
- An API key for an LLM provider. The default is [OpenRouter](https://openrouter.ai)'s free router, which needs no
  paid plan. You can use another provider instead: see [Choosing the model](providers.md).
- The BAML toolchain 0.26, only in a source checkout (step 1).
- A [Rust](https://rustup.rs) toolchain, only in a source checkout or for an install from the sdist (step 2). The
  build compiles the Rust kernels of `rust/kernels`. In a source checkout, rustup installs the release that
  `rust-toolchain.toml` pins.

## Install from PyPI

```bash
pip install ebaml            # or: uv add ebaml
pip install "ebaml[mcp]"     # with the MCP server, or: uv add "ebaml[mcp]"
```

The wheel holds the generated SDK, so it needs no BAML toolchain. Then set the API key (step 3), and go on with
[Usage](usage.md). The wheel needs one version of `baml-bridge`, and it pins that version. To change a prompt or the provider in a
`.baml` file, work from a source checkout.

If a coding agent writes your code, install the [agent skill](agent-skill.md) that ships with the package.

## Work from a source checkout

Steps 1, 2, 4, 5 and 6 are for a source checkout. Step 3 also applies to an installation from PyPI.

### 1. Install the BAML toolchain

```bash
curl -fsSL https://pkg.boundaryml.com/install.sh | sh -s
```

The installer prints a line to add to your shell profile. Add it, then open a new shell:

```bash
. "$HOME/.baml/env"
```

Check it:

```bash
baml --version   # toolchain 0.26 or later
```

If `baml` resolves to an older install (Homebrew `baml`, or `baml-py` in a virtualenv), remove it or put `~/.baml/bin`
first on `PATH`. The old CLIs have no `describe`, `generate add` or `agent` commands.

If a command stops with "the BAML agent skill is required", run `baml agent install` and retry.

### 2. Get the code and install the Python dependencies

Install Rust with rustup:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
```

Then get the code and install the dependencies:

```bash
git clone https://github.com/johnny-godoy/EBaMl.git
cd EBaMl
uv sync
```

`uv sync` builds the package with maturin, which compiles the Rust kernels. The first build takes about a minute.
Later builds use the cache in `target/`. On Windows, Rust also needs the C++ build tools of Visual Studio.

### 3. Set the API key of your LLM provider

For the default provider, OpenRouter:

1. Create an account at <https://openrouter.ai> and open <https://openrouter.ai/settings/keys>.
2. Create a key. Keys start with `sk-or-`.
3. Export it in the shell you run the code from:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

The key is read from the environment when a request is sent. It is never written to a `.baml` file.

Using another provider? Set its variable instead (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ...) and pass `model=` as
described in [Choosing the model](providers.md). Local models (Ollama) need no key.

### 4. Generate the Python SDK

```bash
baml generate
```

This writes the `src/baml_sdk/` package from `baml_src/`, next to `ebaml`, so it imports wherever the project is
installed. Rerun it every time a `.baml` file changes, including when you change the provider.

If `src/baml_sdk/` does not exist, the first use of `describe_graph`, `describe_ebm` or `explain_instance` raises
`SDKUnavailableError`, and its message lists the steps that fix it. `import ebaml` alone runs no command. To let EBaMl
run `baml generate` itself, and `baml toolchain use <version>` after a version skew, set `EBAML_AUTO_GENERATE_SDK=on`. See
[Environment variables](environment-variables.md).

### 5. Check the setup

```bash
OPENROUTER_API_KEY=unused baml test -x root::Live   # offline tests on a scripted client, no network
baml run main                         # prints "hello from baml"
```

These two do not call an LLM, so they pass without a working key or provider. They check the toolchain and the SDK.

### 6. Live test (optional)

Makes real requests to your provider (9 on the OpenRouter free router, so it can be slow or rate limited). It does
nothing without `OPENROUTER_API_KEY`, so with another provider run the example of [Usage](usage.md) instead.

```bash
OPENROUTER_API_KEY=sk-or-... uv run python scripts/llm/openrouter.py
```

It fits a small EBM, runs the three-turn chain directly and checks that the provider reports token usage, then runs
`describe_graph` and `describe_ebm`. It exits non-zero on the first failed assertion.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `baml: command not found` | In a source checkout, the profile line from step 1 is not loaded. Open a new shell or run `. "$HOME/.baml/env"`. |
| `unknown command: describe` (or `generate add`, `agent`) | An older `baml` is first on `PATH`. See step 1. |
| `SDKUnavailableError`, or `ModuleNotFoundError: baml_sdk` | The SDK is not generated or has the wrong version, The message of the error lists the steps. Run `baml generate` (step 4), or set `EBAML_AUTO_GENERATE_SDK=on`. |
| `MissingAPIKeyError` | The key of the provider is not exported in this shell. The message names the variable. See [Choosing the model](providers.md) for the variable of each provider. |
| `APIKeyRejectedError` | The provider rejected the key. Check the key, its account and its credit. |
| `RateLimitedError` | The provider limited the rate. Lower the concurrency, `describe_ebm(DescribeEBMRequest(ebm, max_concurrency=2))`, or pin a paid model. |
| `ProviderUnreachableError` | A request did not reach the provider. Check the network, `HTTPS_PROXY` and `base_url`. |
