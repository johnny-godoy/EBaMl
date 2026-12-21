### Added

- Fourteen `EBAML_*` environment variables set the type checks, the SDK generation, the model, the base URL, the retries, the timeout, the concurrency, the progress bar, the token learning, the cache directory, the log level, the log format, the `baml` command and the handling of unproven inputs. See the page "Environment variables".
- `read_settings` and `Settings` expose the variables. A value that EBaMl cannot read raises `InvalidSettingError`, which names the variable.
- `ModelOptions` has the fields `max_retries` and `timeout_seconds`.
- `EBAML_UNPROVEN_INPUTS=warn` lets the threshold search and the cover check accept finite numbers above 2^900. They report `UnprovenInputWarning` and set the certificate to `False`.

### Changed

- **BREAKING:** EBaMl no longer runs `baml generate` or `baml toolchain use` on its own. A missing or skewed `baml_sdk` raises `SDKUnavailableError` with the manual steps. Set `EBAML_AUTO_GENERATE_SDK=on` to restore the automatic repair.
- A request that runs out of time raises `ProviderUnreachableError`.
