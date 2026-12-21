---
description: "Change how EBaMl behaves with EBAML_ environment variables: type checks, SDK generation, model, limits and log."
---

# Environment variables

EBaMl reads the variables below when it needs them. `import ebaml` reads `EBAML_RUNTIME_TYPE_CHECKS`,
`EBAML_LOG_LEVEL` and `EBAML_LOG_FORMAT`. Every other variable acts when a function runs.

An argument of a function always wins over a variable, and a variable wins over the default. An unset or empty variable
keeps the default. If a variable holds a value that EBaMl cannot read, `import ebaml` or the call raises
`InvalidSettingError`. The message names the variable and the values that it accepts.

```python
from ebaml import read_settings

settings = read_settings({"EBAML_MAX_CONCURRENCY": "4"})
assert settings.max_concurrency == 4
```

## The variables

| Variable | Values | Default |
| --- | --- | --- |
| `EBAML_RUNTIME_TYPE_CHECKS` | `on`, `off`, `warn` | `on` |
| `EBAML_AUTO_GENERATE_SDK` | `on`, `off` | `off` |
| `EBAML_BAML_BIN` | the path of the `baml` command | search `PATH` and `~/.baml/bin` |
| `EBAML_UNPROVEN_INPUTS` | `reject`, `warn` | `reject` |
| `EBAML_MODEL` | `provider/model` | the default clients of the BAML code |
| `EBAML_BASE_URL` | the address of a server | the address of the provider |
| `EBAML_MAX_RETRIES` | a whole number of 0 or more | `2` |
| `EBAML_TIMEOUT_SECONDS` | a whole number of 1 or more | the timeout of the BAML client |
| `EBAML_MAX_CONCURRENCY` | a whole number of 1 or more | `8` |
| `EBAML_PROGRESS` | `on`, `off` | `off` |
| `EBAML_TOKEN_LEARNING` | `on`, `off` | `off` |
| `EBAML_CACHE_DIR` | a directory | `$XDG_CACHE_HOME/ebaml`, or `~/.cache/ebaml` |
| `EBAML_LOG_LEVEL` | `debug`, `info`, `warning`, `error`, `critical` | the configuration of structlog |
| `EBAML_LOG_FORMAT` | `console`, `json` | `console` when the level is set |

A flag accepts `on`, `true`, `yes` and `1` for yes, and `off`, `false`, `no` and `0` for no.

## Type checks

`beartype` checks the type hints of each function of `ebaml` at run time. `EBAML_RUNTIME_TYPE_CHECKS=off` removes the
checks and makes calls faster. `warn` reports a broken hint as a `UserWarning` and lets the call go on.
The variable acts at import, so set it before the first `import ebaml`.

## The generated SDK

`import ebaml` never runs a command. If the `baml_sdk` package is missing or has the wrong version, the first call that
needs it raises `SDKUnavailableError`, and the message lists the steps that fix it by hand.

To let EBaMl run `baml generate` for you, set `EBAML_AUTO_GENERATE_SDK=on`. Use `EBAML_BAML_BIN` when the `baml`
command is not on `PATH`.

## Unproven inputs

The Lean proofs of the numeric kernels cover finite numbers up to 2^900. By default, a larger number raises
`UnsupportedModelError`. With `EBAML_UNPROVEN_INPUTS=warn`, the threshold search and the kernels of a covering problem accept
a finite number above that bound and report `UnprovenInputWarning`. The result then has the status
`INPUT_OUTSIDE_PROVED_RANGE`, and `MinimalityStatus.is_optimal` is false. Non-finite numbers and wrong shapes fail in
every mode.

## Model and limits

`EBAML_MODEL` and `EBAML_BASE_URL` set the model of each call that has no `model=` argument. `EBAML_MAX_RETRIES` and
`EBAML_TIMEOUT_SECONDS` fill the options that `ModelOptions` leaves empty. A request that runs out of time raises
`ProviderUnreachableError`. `EBAML_MAX_CONCURRENCY` and `EBAML_PROGRESS` set the defaults of `DescribeEBMRequest`. See
[Choosing the model](providers.md).

## Token weights

`EBAML_TOKEN_LEARNING=on` lets a shared learner improve the token estimate from each reply and save it when the process
ends. The weights live in `token_weights.json` in `EBAML_CACHE_DIR`.

## Log

`EBAML_LOG_LEVEL` and `EBAML_LOG_FORMAT` configure structlog at import. The events go to the error stream. With neither
variable set, `import ebaml` leaves the configuration of your application alone.
