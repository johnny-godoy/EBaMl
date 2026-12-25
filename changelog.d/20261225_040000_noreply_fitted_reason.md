### Added

- `LocalFacts.fitted_sufficient_reason`: if no sufficient reason holds at `confidence_level`, the facts give the set that fixes the prediction of the model as it was fitted. The explanation in words gives both results, and says that the uncertainty of the model can change the second one.

### Changed

- **BREAKING:** The keys of the fact texts that name the confidence say what the search asked for: `asked_for_a_flip_at_confidence` and `asked_for_a_guarantee_at_confidence` for a data scientist, and `asked_for_a_flip_even_if_the_model_is_somewhat_off` and `asked_for_a_guarantee_even_if_the_model_is_somewhat_off` for a layperson. A subclass of `Audience` that returns the names `flip_holds_...` or `guarantee_holds_...` must use these names.
