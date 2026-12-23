# Edit a fitted EBM

An `EditSession` keeps every edit as a revision with a reason. It calls no LLM.

## Contents

- [Work in this order](#work-in-this-order)
- [Selections](#selections)
- [Edits](#edits)
- [Constraints](#constraints)
- [Effect on data](#effect-on-data)
- [Undo, review and save](#undo-review-and-save)

## Work in this order

1. Read the graph: `print(EBMGraph.from_ebm(ebm, feature_index).to_text())`.
2. `session.preview(edit)`, and read the changed bins and `weight_share`, the share of the training rows that it reaches.
3. `session.apply(edit, message)`. The message is the business reason, and it must not be empty.
4. Check the constraints and the effect on data.
5. Tell the user what changed. A person reviews the edits, then the code saves.

If several edits meet the requirement, choose the one that changes the fewest scores.

Do not write to `ebm.term_scores_` yourself. Its positions are off by one from the bins, because position 0 is the missing
bin, and the bagged scores and the standard deviations would no longer agree with the scores.

## Selections

| Selection | Bins |
| --- | --- |
| `Bins(first, last)` | Bin numbers from 0, both ends included, in the order of the graph text. |
| `ValueInterval(low, high)` | Every bin that overlaps the interval, so it can reach beyond it. `None` is an open end. |
| `Categories(["a", "b"])` | Bins of a nominal feature. |
| `WholeGraph()` | Every real bin, without the missing and the unseen bin. |
| `MissingBin()`, `UnseenBin()`, `EveryBin()` | The special bins, or all bins with them. |

## Edits

| Requirement | Edit |
| --- | --- |
| The score must not fall or rise with the feature | `Monotonize(feature, "increasing")` or `"decreasing"` |
| Set or move scores | `SetScores(feature, selection, value)`, `Shift(feature, selection, delta)` |
| Remove a jump or a dip | `Interpolate(feature, selection)`, `FitLine(feature, selection)`, `Align(feature, selection, "left")` |
| Cap the influence of a feature | `Clip(feature, selection, low, high)`, `Scale(feature, factor)`, `LimitSteps(feature, step)` |
| Do not use a feature at all | `RemoveFeature(feature)`, which also removes its pair terms. `ZeroTerm(feature)` leaves them. |
| Give part of a bin its own score | `SplitBin(feature, at)`, then `SetScores` |
| Edit a pair term | `SetCells`, `ShiftCells`, `ScalePairTerm`, `ZeroPairTerm`, `PurifyPairTerm` |

Scores are on the scale of the link: log-odds for a classifier, the unit of the target for a regressor. A shift of 0.1
is not 10 percentage points. For a multiclass model, pass `class_label=` to edit one class. The same shift of every
class changes no probability.

## Constraints

`check_constraints` returns one violation for each broken constraint, with the edit that repairs it:

```python
from interpret.glassbox import ExplainableBoostingClassifier

from ebaml import Bounded, EditSession, FixedScore, MaxStep, MissingBin, Monotone, Unused, check_constraints

ebm = ExplainableBoostingClassifier(interactions=0).fit(X, y)
session = EditSession(ebm)
constraints = [
    Monotone("fare", "increasing"),
    MaxStep("fare", 2.0),
    Bounded("age", -2.0, 2.0),
    FixedScore("age", MissingBin(), 0.0),
    Unused("siblings"),
]
for violation in check_constraints(session.model, constraints):
    print(session.preview(violation.repair).to_text())
    session.apply(violation.repair, f"Policy: {violation.description}")
remaining = check_constraints(session.model, constraints)  # one repair can break another constraint
```

`Monotone` reads the main effect only. If a scored pair term uses the feature, the prediction can still break the order.
The report names those terms in `EditReport`, so pass that on to the user.

## Effect on data

A global metric hides the harm of a local edit. `edit_effect` compares the original model with the edited one on all rows,
on the rows that the last edit changed, and on a subgroup. It takes a narwhals frame:

```python
import narwhals as nw

from ebaml import Subgroup, edit_effect

effect = edit_effect(session, nw.from_native(X), y, Subgroup("siblings", 0))
for scope in effect.scopes:
    print(scope.scope, scope.row_count, scope.original.accuracy, scope.current.accuracy)
```

## Undo, review and save

```python
session.undo()
session.redo()
for row in session.history_table():
    print(row.short_id, row.edit_type, row.reason, row.reviewed)
original = session.model_at("original")
```

`session.save("model.skops", "Pricing policy of 2026", author="Ada")` writes the model and `model.skops.history.json`. It
never overwrites a file, and it raises `UnreviewedEditError` while an edit is not reviewed. `session.review(entry_id)`
records that a person read the edit, so call it only where the program has that confirmation, for example after a
prompt that shows the report. If no person can review, tell the user, and let them decide on `allow_unreviewed=True`.

`EditSession.replay(ebm, history)` applies a saved history to the same original model again.
