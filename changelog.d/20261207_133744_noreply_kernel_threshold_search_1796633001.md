### Added

- **BREAKING:** `MinimalityStatus.FLOAT_NEAR_TIE` marks a counterfactual or a sufficient reason of one margin whose sort met a sum too close to the threshold for the floating-point arithmetic. The set is the answer of the code, but `is_optimal` is false, the lower bound is zero, and the prompts do not call it the smallest.

### Changed

- The minimum change and the minimum sufficient reason of one margin come from a compiled Rust kernel. A Lean proof shows that a certified answer of the kernel is the exact minimum of the model, with the floating-point errors bounded. For a regressor or a multiclass classifier, the proof takes the offset of the margin and the differences of the scores as the code rounds them.
- The local explanations reject a model with a score or a standard deviation above 2^900 in size with `UnsupportedModelError`, because the error bound of the threshold search assumes that no sum overflows.
