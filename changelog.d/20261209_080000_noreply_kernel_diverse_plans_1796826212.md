### Changed

- The diverse plans of a counterfactual remove the bins of each plan from the reachable bins in a compiled Rust kernel. A Lean proof shows that the reachable bins after each plan are the limits of Theorem 3 of the recourse paper, so the next plan uses no change of an earlier plan and costs at least as much.
