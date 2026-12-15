### Added

- `model_structure` reads the structure of the terms of an EBM: `Additive` (main effects only) or `Pairwise` (at least one pair term with a score other than zero). It is the first step of the support for pair terms.
- `LocalFacts.zero_pair_terms` names the pair terms whose scores are all zero. Such a term changes no prediction, so the local explanations leave it out and name it.

### Changed

- **BREAKING:** Every entry point rejects a model with a term of three or more features with an `UnsupportedModelError`, before any LLM call. The message names the terms and the fix steps: fit with pairs only, or remove the terms with `ebm.remove_terms`.
- The local explanations accept a model whose pair terms have zero scores, because such a model predicts as a model without pair terms.
