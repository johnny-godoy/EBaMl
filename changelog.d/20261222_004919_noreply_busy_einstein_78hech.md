### Added

- The status `MinimalityStatus.INPUT_OUTSIDE_PROVED_RANGE` marks a counterfactual, a sufficient reason or a cover whose numbers are outside the range that the proofs cover (`EBAML_UNPROVEN_INPUTS=warn`). The explanation then never calls the set the smallest, and it does not report a near tie that does not exist.

### Fixed

- With `EBAML_UNPROVEN_INPUTS=warn`, a search of a covering problem on numbers above 2^900 finishes with a warning. It raised `UnsupportedModelError` at its last step.
- A relative path in `EBAML_BAML_BIN` resolves against the working directory, and not against the source checkout.
- The runtime type checks of `beartype` cover the exception classes of `ebaml`.
