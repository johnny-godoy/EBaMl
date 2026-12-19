### Added

- `explain_instance`, `compute_local_facts` and the MCP tool `explain_prediction` explain a model with pair terms. The counterfactual, the sufficient reason and the recourse options are the solutions of integer programs over the finest bins of each feature. `LocalOptions.search` must be a `MipCover`, whose backend and time limit the programs use. The result says if the solver proved the optimum (`SOLVER_PROOF`) or ended at the time limit (`UNPROVED`). A Lean proof covers the cell variables of the programs, and no proof covers the solver.
- `OrToolsBackend.solve_program` solves a binary program. The protocol `ProgramBackend` names it.
- The contributions of a model with pair terms list each pair term with the values of both features.

### Changed

- A model with a pair term that has a score no longer raises `UnsupportedModelError` in the local explanations. A term of three or more features still does.
