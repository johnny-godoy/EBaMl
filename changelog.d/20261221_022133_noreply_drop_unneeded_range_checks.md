### Changed

- The linear model of a covering problem accepts every finite gain, worst case and scale whose quotient is at most
  2^1000 in size, which are the hypotheses of its Lean theorems. It drops the limit of 2^500 on the numbers and the
  limit of 2^-500 on the scales, so a margin of only very small or subnormal numbers no longer raises
  `UnsupportedModelError`.

### Fixed

- The linear model rejects a noise level that is not finite with `UnsupportedModelError`, because its theorems need a
  finite one.
