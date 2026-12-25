### Changed

- The search for a plan with costs is faster, because the solver sees only the bins that a cheapest plan can need. The cost of the plan stays the lowest one.
- Several plans with costs are found faster: the cost strategy runs once for all plans, and the solver starts at once on the small program.
