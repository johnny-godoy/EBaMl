### Fixed

- The default solver of the counterfactuals and the sufficient reasons keeps its time limit. HiGHS could loop with no end in its presolve, most often for a plan that each outer bag must accept, and the call never returned.
