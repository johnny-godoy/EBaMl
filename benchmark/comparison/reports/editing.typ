#import "report.typ": *

#let data = results("editing")
#let edits = data.page_edits
#let done = edits.filter(edit => edit.error == "")
#let tools = done.map(edit => edit.tool).dedup()
#let names = (diabetes: "Diabetes", heloc: "HELOC", "lending-club": "LendingClub", compas: "COMPAS", adult: "Adult", german: "German Credit", taiwan: "Taiwan default")

#let method-names = (original: "Original", ebaml: "EBaMl", interpretml-monotonize: "InterpretML monotonize", interpretml-refit: "Fitted again")
#let feature-count = edits.map(edit => (edit.dataset, edit.feature)).dedup().len()
#let dataset-count = edits.map(edit => edit.dataset).dedup().len()
#let small(value) = if value < 0.0001 [< 0.0001] else { fixed(value, 4) }
#let most-of(rows, field) = calc.max(..rows.map(row => row.at(field)).filter(value => value != none))
#let largest-change-of-auc = calc.max(..data.repairs.map(repair => calc.abs(repair.auc - only(data.repairs, dataset: repair.dataset, method: "original").auc)))
#let heloc(method) = only(data.repairs, dataset: "heloc", method: method)

#show: report.with(
  title: "Editing: EBaMl and GAM Changer",
  question: [Does an edit in code change the model exactly as the same edit in the visual tool, and what does a repair of a domain rule cost?],
)

= Summary

- *The edits agree.* EBaMl makes the same edit as each of the #tools.len() tools of GAM Changer, on #feature-count graphs of #dataset-count datasets. The largest
  difference of a score is #most-of(done, "difference"), and the file of GAM Changer rounds to 0.0001.
- *An alignment to one side needs care.* GAM Changer aligns to the first or the last selected bin, and EBaMl aligns to the
  neighbor outside the selection. With the same bins, the results differ by up to #fixed(most-of(done, "same_selection_difference"), 2).
- *A repair by EBaMl keeps the missing records of HELOC in place.* It moves the class of #percent(heloc("ebaml").flipped, digits: 1) of the people, and
  `monotonize` moves #percent(heloc("interpretml-monotonize").flipped, digits: 1). On the three other datasets, the two repairs give the same model.
- *A repair is cheap.* The AUC changes by at most #fixed(largest-change-of-auc, 4) for each way and each dataset.

= The original method

GAM Changer @gamchanger is a visual tool. A person selects bins of a graph with the mouse and applies a tool: make
the scores increasing or decreasing, interpolate, fit a line, align, or delete. The page shows the metrics on up to 5000 rows,
and it saves the history to a file. Its authors evaluate it with seven data scientists, and they report no numeric
comparison. The paper therefore gives a list of tools and workflows to match, and no score to beat.

EBaMl makes the edits in code (`EditSession`), so a script or an agent can make them, and it reads and writes the files
of GAM Changer.

= Part 1: the same edits in both tools

*Protocol.* The suite writes the page of GAM Changer 0.1.13 for a fitted EBM and opens it in a headless Chromium. For the
four most important continuous features of each dataset, it selects the middle bins by mouse, clicks each tool, commits the edit and
saves the file. EBaMl then makes the same edit on the same model. The suite compares the scores of each bin.

#figure(
  caption: [The largest difference of any score between the two tools, over all datasets and features. The file of GAM Changer rounds each score to four decimals, so a difference below 0.0001 is equality.],
  table(
    columns: 6, align: (left, right, right, right, right, right),
    table.hline(),
    table.header([Tool of GAM Changer], [Edits], [Largest change by the edit], [Difference, same bins], [Difference, adapted bins], [Difference, file read back]),
    table.hline(),
    ..tools.map(tool => {
      let own = where(done, tool: tool)
      let most(field) = most-of(own, field)
      (
        tool, str(own.len()), fixed(most("largest_change"), 2), small(most("same_selection_difference")), small(most("difference")), small(most("read_difference")),
      )
    }).flatten(),
    table.hline(),
  ),
) <tools>

The column _adapted bins_ moves the selection of an alignment by one bin, so that both tools read the same target score. The two tools then agree for
every edit. The column _same bins_ shows what happens to a user who copies a selection as it is. EBaMl also rejects an alignment to the right when the selection
ends at the last bin, because no neighbor exists: #where(done, same_selection_difference: none).len() of the edits with the same bins.

The last column shows the way back. EBaMl opens the file that GAM Changer saved, and each score is the one of the file.

An edit takes EBaMl at most #duration(most-of(done, "ebaml_seconds")).

= Part 2: the repair of a domain rule

*Protocol.* The paper names a common reason for an edit: a graph that breaks a rule of the domain, such as a risk that must
not fall when the blood sugar rises. Each dataset gets a short list of monotone rules. Four models are compared:

- the _original_ EBM;
- the repair of _EBaMl_, which finds each broken rule and applies the repair that it suggests;
- `monotonize` of _InterpretML_ @interpretml for each feature with a rule;
- an EBM _fitted again_ with `monotone_constraints`.

#figure(
  caption: [The cost of each repair on the test rows. _Moved_ is the mean absolute change of the log-odds. _Flipped_ is the share of the people whose class changes.],
  table(
    columns: 8, align: (left, left, right, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Model], [Broken rules], [AUC], [Log loss], [Moved], [Flipped], [Time]), table.hline(),
    ..data.repairs.map(repair => repair.dataset).dedup().map(dataset => (
      ..where(data.repairs, dataset: dataset).enumerate().map(((position, repair)) => (
        if position == 0 { names.at(dataset) } else [], method-names.at(repair.method, default: repair.method), [#repair.broken of #repair.rules], fixed(repair.auc, 4),
        fixed(repair.loss, 4), fixed(repair.moved, 3), percent(repair.flipped, digits: 1), if repair.seconds == 0 [–] else { duration(repair.seconds) },
      )).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <repairs>

*On Diabetes, LendingClub and COMPAS*, `monotonize` and EBaMl give the same scores, because both fit the nearest monotone graph with the
weights of the training rows. The difference is in the work: EBaMl finds the broken rules and proposes each repair, and a user of `monotonize` names each
feature.

*On HELOC*, the features hold negative codes for missing records. `monotonize` treats these codes as the lowest values, so it moves their
scores by up to #fixed(heloc("interpretml-monotonize").codes_moved, 2). A new fit with constraints does the same (#fixed(heloc("interpretml-refit").codes_moved, 2)).
The rule of EBaMl covers a range of values, so the codes move by at most #fixed(heloc("ebaml").codes_moved, 2). The AUC of EBaMl is #fixed(heloc("ebaml").auc, 4), against
#fixed(heloc("interpretml-monotonize").auc, 4). A user of `interpret` can code these records as missing values, but only before the fit.

The original model breaks #heloc("original").broken of the #heloc("original").rules rules of HELOC. A new fit repairs them too, and it also changes the graphs with no rule,
because all the graphs share the fit.

= Limits

- The rules of HELOC follow the monotone constraints of the FICO challenge. They come from memory and not from a file of
  the challenge, so check them against the source before a paper uses them.
- A rule covers the values from 0 up. HELOC codes a missing record as a negative number, and those bins have no order.
- The time in the browser includes the waits of the script. It says nothing about the speed of a person.
- GAM Changer shows the effect of an edit while a person makes it. This report does not measure how a person works.
- A repaired model fits the rule and not the data, so a small loss of accuracy is expected. The report does not say
  whether a rule is right.

= How to run it again

```bash
uv sync --group comparison
uv run --group comparison playwright install chromium
uv run --group comparison python benchmark/run.py comparison editing
```
