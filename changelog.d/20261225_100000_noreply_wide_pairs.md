### Changed

- `PairGraph.to_text` merges the bins of a pair term by up to 30 % of the range of the scores, so a large term gets a text at a small token budget. Above 10 %, the text says how far a score can be from the model.
