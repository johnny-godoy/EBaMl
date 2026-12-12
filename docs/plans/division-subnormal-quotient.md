# Plan: prove the division of `Float` for quotients below the smallest subnormal number

You are a senior engineer who writes Lean 4 proofs and floating-point error analysis. You will close one gap of
`proofs/vendor/lean-ieee754/FP/Native/Division.lean`. Read `CLAUDE.md` and every file in `.claude/rules/` first, with
special care for `proofs.md`, `semantic-contracts.md` and `prek-and-ignores.md`, because the hooks enforce them and
`prek run --all-files` must pass before you finish.

This plan is a follow-up that belongs to no milestone of `ROADMAP.md`. The user chose to leave the gap open for now
and asked for this plan so that the proof can be done later. Do it only when the user asks.

<goal>
Today `float_div_equiv` and `div_value` (`proofs/EBaMlProofs/GraphSimplification/FloatOrder.lean`) prove that the
division of Lean's `Float` rounds the exact quotient to the nearest binary64 number, but only when the quotient `x / y`
is zero or at least the smallest subnormal number (`hsmall`). The goal is to remove `hsmall`: the theorem then holds
for every finite `x`, every finite `y ≠ 0`, and every quotient below the overflow threshold. A nonzero quotient below
the smallest subnormal number rounds to zero or to the smallest subnormal number, by round to nearest, ties to even.
The theorem must state which one.
</goal>

<context>
These facts were true when the plan was written. Check each one again before you act on it.

- `hsmall` exists because the rounding theorems of `FP/Native/Accuracy.lean` (vendored, unchanged from
  lean-ieee754 `529ed78`) need a positive integer quotient `q` of `divCore` and the hypothesis
  `t ≤ S.targetExponent (totalExponent q t)` (`div_target_le` in `Division.lean`). For a nonzero quotient below the
  smallest subnormal number, the integer quotient of `divCore` is zero, so the theorems do not apply.
- `Division.lean` is not part of lean-ieee754. EBaMl wrote it. Its theorems are `div_exponent_le`, `div_unpacked`,
  `div_words` and `float_div_equiv`. Upstream has no division theorem. Do not contact upstream.
- Who uses the condition: K11 (`Kernels/MipEncodingError.lean`, the structure `QuotientFits`) and nothing else. K13
  needs no division, because the mean cancels in the difference of two centred scores. `QuotientFits` and the range
  check of `ebaml.core.model_kernels` (`UnsupportedModelError` outside `[2**-500, 2**500]`) keep every quotient of K11
  inside the condition.
</context>

<stages>
1. **Read the remainder.** Read `divCore` and the unpacked division in the vendored files. Find what the code does when
   the integer quotient is zero and the remainder is not: does it set a sticky bit, and does the result then round
   to zero or to the smallest subnormal number? Write the answer as a short comment in `Division.lean`. If the code
   does not round correctly in this range, stop and report it to the user, because then the theorem is false.
2. **State the case.** Add a theorem `float_div_tiny` for `0 < |x / y| < minSubnormal`. The value is
   `roundFinite (x / y)`, which is `0` below half of the smallest subnormal number, and the smallest subnormal number
   above it. Treat the tie at exactly half of it as the rule of ties to even says (the result is zero).
3. **Prove it.** Prove the case from the definitions of `divCore`, without a new axiom. Reuse `div_unpacked` for the
   normal part, and add only the part for a zero integer quotient.
4. **Merge the cases.** Remove `hsmall` from `float_div_equiv` and `div_value` by a case split on the size of the
   quotient. Remove `hsmall` from every caller. `QuotientFits` then needs no lower bound on the quotient.
5. **Relax the range check (optional).** If the user wants it, lower the bound `2**-500` of
   `ebaml.core.model_kernels` and update the paper. The result of K11 must still follow from the error bound with the
   absolute term `η` of the paper.
</stages>

<tests>
- No Python test is needed for stages 1 to 4. Lean checks the theorem.
- For stage 5, add a unit test of `model_kernels` with a coefficient below the old bound, and a differential test of
  at least 100,000 cases against an exact `Fraction` oracle.
</tests>

<documentation>
- Remove the limit about the quotient from `proofs/vendor/lean-ieee754/README.md`, from the paper of the graph
  simplification (`proofs/papers/graph-simplification/paper.typ`) and from the paper of the local explanations
  (section 12.11).
- Update the Lean commit in the appendix of each paper, and the axiom output lines. Every printed theorem must depend
  on exactly `propext`, `Classical.choice` and `Quot.sound`.
- Render the changed pages and look at them, as step 7 of `.claude/rules/proofs.md` says.
- Write all prose in the ASD-STE100 style of `.claude/rules/writing-style.md`.
</documentation>

<release>
A change of `proofs/` and the docs has no user-visible change and needs no fragment. Stage 5 changes `src/ebaml/` and
needs one. Give stages 1 to 4 one pull request and stage 5 its own.
</release>

<done>
- `float_div_equiv` and `div_value` have no `hsmall` hypothesis.
- `rg -n "hsmall" proofs/EBaMlProofs proofs/vendor` finds nothing.
- `cd proofs && lake build`, the axiom check of `proofs.yml`, `prek run --all-files` and the strict docs build pass.
</done>
