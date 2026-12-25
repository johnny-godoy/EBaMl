### Added

- `ebaml-chat` and `ebaml-mcp` take `--min-support`, the share of the training data that a value needs to count as realistic. By default (0.01), the chat explains a prediction for the realistic values and says so. With `--min-support 0`, the explanation covers every value of the training data, the rare ones too.
- The MCP tool `explain_prediction` takes `min_support` and `accepted_by_bags`.
