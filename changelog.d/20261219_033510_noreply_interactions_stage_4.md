### Added

- The MCP tools `get_graph`, `get_graph_image` and `describe_graph` read a pair term by its name, such as `"age & income"`: the table, the heat map and the description of the pair term. The graph of a feature names the pair terms of the feature.
- `list_features` of the MCP server lists the pair terms with their importance.
- The MCP tool `describe_model` takes `describe_pairs`, which adds a description of each pair term to the summary.

### Changed

- **BREAKING:** The MCP tools `get_graph` and `get_graph_image` take the argument `term` in place of `feature`, and the resource is `ebm://graphs/{term}`. By default, `max_tokens` of `get_graph` is 3000 for a feature and 16000 for a pair term.
- **BREAKING:** The MCP tool `describe_feature` is `describe_graph`, and it takes `term`.
- **BREAKING:** The result of `get_model_summary` names the pair terms with a score in `pair_terms`, and the pair terms whose scores are all zero in `zero_pair_terms`, in place of `skipped_terms`.
- The MCP agent of `ebaml-chat` reads the pair terms of each feature that matters.
