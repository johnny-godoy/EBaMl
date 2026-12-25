### Changed

- Among plans of the same cost, `compute_local_facts` returns the one whose scores leave the most room for a new fit of the model. This applies to a plan with costs or with a target class. On the LendingClub data, 84 % of the new fits accept the plan, and 75 % accepted it without this choice.
