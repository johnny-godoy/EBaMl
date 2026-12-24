#import "report.typ": *

#let data = results("editing")
#let edits = data.page_edits
#let done = edits.filter(edit => edit.error == "")
#let tools = done.map(edit => edit.tool).dedup()
#let names = (diabetes: "Diabetes", heloc: "HELOC", "lending-club": "LendingClub", compas: "COMPAS", adult: "Adult", german: "German Credit", taiwan: "Taiwan default")

#show: report.with(
  title: "Editing: EBaMl and GAM Changer",
  question: [Does an edit in code change the model exactly as the same edit in the visual tool, and what does a repair of a domain rule cost?],
)

= Summary

FINDINGS

= The original method

GAM Changer @gamchanger is a visual tool. A person selects bins of a graph with the mouse and applies a tool: make
the scores increasing or decreasing, interpolate, fit a line, align, or delete. The page shows the metrics on up to 5000 rows,
and it saves the history to a file. Its authors evaluate it with seven data scientists, and they report no numeric
comparison. The paper therefore gives a list of tools and workflows to match, and no score to beat.

EBaMl makes the edits in code (`EditSession`), so a script or an agent can make them, and it reads and writes the files
of GAM Changer.

= Part 1: the same edits in both tools

*Protocol.* The suite writes the page of GAM Changer 0.1.13 for a fitted EBM and opens it in a headless Chromium. For the
three most important continuous features of each dataset, it selects the middle bins by mouse, clicks each tool, commits the edit and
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
      let most(field) = calc.max(..own.map(edit => edit.at(field)))
      let small(value) = if value < 0.0001 [< 0.0001] else { fixed(value, 4) }
      (
        tool, str(own.len()), fixed(most("largest_change"), 2), small(most("same_selection_difference")), small(most("difference")), small(most("read_difference")),
      )
    }).flatten(),
    table.hline(),
  ),
) <tools>

DISCUSSION1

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
        if position == 0 { names.at(dataset) } else [], METHODNAMES.at(repair.method, default: repair.method), [#repair.broken of #repair.rules], fixed(repair.auc, 4),
        fixed(repair.loss, 4), fixed(repair.moved, 3), percent(repair.flipped, digits: 1), if repair.seconds == 0 [–] else { duration(repair.seconds) },
      )).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <repairs>

DISCUSSION2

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
