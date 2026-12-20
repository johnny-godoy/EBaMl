### Changed

- The linear model of a covering problem accepts a gain, a worst case or `epsilon` of any size up to 2^500, subnormal
  numbers included, because a Lean proof covers the division of `Float` for a quotient below the smallest subnormal
  number. A scale must be from 2^-500 to 2^500 in size.
