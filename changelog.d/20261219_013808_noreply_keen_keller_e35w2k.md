### Added

- `describe_pair_graph` and `describe_pair_graph_async` describe the graph of a pair term (`"a & b"`) in plain words, in the text, vision and mixed modes. `DescribePairGraphRequest` holds the model and the name of the term.
- `DescribeEBMRequest(describe_pairs=True)` makes `describe_ebm` describe each pair term whose scores are not all zero, and the summary covers these terms too. It is off by default, because each pair term costs one more conversation with the LLM.
- `GraphOptions(pair_max_tokens=...)` sets the token budget of the table of a pair term. The default is 16000 tokens.
- `ModelStructure.scored_pair_terms` names the pair terms whose scores are not all zero.

### Changed

- The description of a main effect names the pair terms that its feature also acts in, because the graph of the feature does not show them.
- The summary of `describe_ebm` names the pair terms that it leaves out: each pair term whose scores are all zero, and each other pair term when `describe_pairs` is off. An `interactions_skipped` warning gives the same names with the reason.

### Removed

- **BREAKING:** `EBMDescription.skipped_terms` and the `skipped_terms` field of the result of the MCP tool `describe_model`. The summary text and the `interactions_skipped` warning name the pair terms that a description leaves out.
- **BREAKING:** `EBMDescription.failed_features` is `failed_terms`, and `FeatureFailure` is `TermFailure` with the field `term`, because a failed description can be of a pair term. The result of the MCP tool `describe_model` has `failed_terms`, each with `term`. The log events are `terms_failed`, with the key `terms`, and `truncated_reply`, with the key `term`.
