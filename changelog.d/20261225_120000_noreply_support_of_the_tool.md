### Added

- The MCP tool `explain_prediction` takes `min_support` and `accepted_by_bags`. With `min_support` 0, the sufficient reason holds for every value of the training data, and not only for the realistic ones, so `ebaml-chat` can answer "which features fix the prediction whatever the others are?".
