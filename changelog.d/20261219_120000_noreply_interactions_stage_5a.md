### Added

- The edits `ShiftCells`, `SetCells`, `ScalePairTerm` and `ZeroPairTerm` change the scores of a pair term. `ShiftCells` and `SetCells` select the rows and the columns of the term with the selections of a main effect. A multiclass classifier takes `class_label`.
- The edit `PurifyPairTerm` moves the weighted mean of each row and of each column of a pair term into the main effects of its two features. It changes no prediction.
- The report of an edit of a pair term has `pair_term`, and each change names a cell. A session applies, undoes, replays and measures these edits on data like the other edits.

### Changed

- **BREAKING:** `save_gamchanger` raises an `UnsupportedModelError` for a model with a pair term that has a score. The message names the pair terms. Before, the file left them out and the result named them in `left_out`.
