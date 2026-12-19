### Added

- The MCP edit tools `preview_edit` and `apply_edit` take the edits of a pair term (`ShiftCells`, `SetCells`, `ScalePairTerm`, `ZeroPairTerm`, `PurifyPairTerm`). The fields `rows` and `columns` select the cells with the same selections as a main effect.
- `list_bins` gives the bins of the rows and of the columns of a pair term, with the training weight of each bin.

### Changed

- **BREAKING:** The MCP tool `list_bins` takes the argument `term` in place of `feature`.
