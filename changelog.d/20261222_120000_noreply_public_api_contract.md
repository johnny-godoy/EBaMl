### Added

- `ebaml` exports the types of a solver backend for models with pair terms: `ProgramBackend`, `BinaryProgram`, `LinearConstraint` and `ProgramResult`. The guide "Your own solver backend" shows both methods that a backend needs.
- `ebaml` exports `TokenLearner`, `TokenEstimator`, `JSONObject`, `Direction`, `MonotoneDirection`, `AlignTarget`, `HistoryKind`, `RevisionInfo`, `RowChanges` and `ClassChange`, so no option, result or custom audience of the guides needs an import from a submodule.
- The docs page "Stability" says what the public API covers and which classes keep a promise for your subclass.

### Changed

- The public Python API is the names that `ebaml` exports. The submodules and `ebaml.benchmark` are internal and can change in any release. The page "API reference" lists each exported name.
