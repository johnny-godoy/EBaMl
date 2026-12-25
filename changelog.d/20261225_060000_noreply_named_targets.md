### Added

- `explain_instance` checks that the counterfactual says how far each input must go. A text that leaves it out, or that shows the name of a field such as `is_optimal`, goes back to the LLM once. If the target is still missing, `ebaml` adds the computed values to the text and lists them in the new field `LocalExplanation.added_changes`.
