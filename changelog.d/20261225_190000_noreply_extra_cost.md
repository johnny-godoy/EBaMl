### Added

- `MipCover(extra_cost=0.05)` is a shortcut for recourse plans with costs. The search may stop at a plan that costs at most this share more than the cheapest one, and `minimality` says `WITHIN_EXTRA_COST`. The default stays exact.
