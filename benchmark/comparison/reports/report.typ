// Shared parts of the comparison reports: how a result reads as text, as a table cell and as a chart.
// Each report reads the JSON files of ../results, so a new run of a suite changes the numbers of the report.

#import "/proofs/papers/style.typ": paper

#let accent = rgb("#257de0")
#let context-mark = rgb("#8a8a8a")
#let quiet = rgb("#666666")
#let hairline = rgb("#e7e7e7")

#let results(suite) = json("../results/" + suite + ".json")

// The suites that are work in progress. A suite removes its own entry when it writes a new result.
#let pending = json("../results/pending.json")
#let is-measured(suite) = pending.at(suite, default: (measured: true)).measured
#let pending-note(suite) = if suite in pending {
  block(fill: rgb("#fff6e5"), inset: 8pt, radius: 3pt, width: 100%)[*Work in progress.* #pending.at(suite).reason]
}

// The page of a report: its title, its question, the body and the references.
#let report(title: none, question: none, body) = {
  show: paper.with(title: title)
  set table(stroke: none, inset: (x: 5pt, y: 3.6pt))
  set table.hline(stroke: 0.6pt + rgb("#191919"))
  show figure.where(kind: table): set figure.caption(position: top)
  show figure: set block(above: 1.4em, below: 1.4em)
  show figure.caption: set text(size: 9.5pt)
  align(center, text(size: 17pt, weight: "bold", title))
  v(0.2em)
  align(center, text(fill: quiet)[Comparison report of EBaMl. This is a report of measurements, not a paper.])
  v(0.6em)
  block(fill: rgb("#f4f7fb"), inset: 10pt, radius: 3pt, width: 100%)[*Question.* #question]
  block(inset: (x: 10pt), text(size: 9.5pt, fill: quiet)[*Exploratory.* No plan fixed the hypotheses or the sample size of this report before
    its runs. Its results suggest hypotheses, and they confirm none.])
  body
  bibliography("references.yml", title: "References", style: "ieee")
}

// ---- Numbers ----------------------------------------------------------------------------------------------------

#let fixed(value, digits) = {
  let text = str(calc.round(float(value), digits: digits))
  if digits == 0 { return text.split(".").first() }
  let parts = text.split(".")
  let decimals = if parts.len() > 1 { parts.last() } else { "" }
  parts.first() + "." + decimals + "0" * (digits - decimals.len())
}
#let percent(value, digits: 0) = fixed(100 * value, digits) + " %"
#let mean(estimate, digits: 2) = if estimate == none { [–] } else { fixed(estimate.mean, digits) }
#let share(estimate, digits: 0) = if estimate == none { [–] } else { percent(estimate.mean, digits: digits) }
#let interval(estimate, digits: 2) = if estimate == none { [–] } else {
  [#fixed(estimate.mean, digits) #text(size: 0.85em, fill: quiet)[\[#fixed(estimate.low, digits), #fixed(estimate.high, digits)\]]]
}
#let share-interval(estimate) = if estimate == none { [–] } else {
  [#percent(estimate.mean) #text(size: 0.85em, fill: quiet)[\[#fixed(100 * estimate.low, 0), #fixed(100 * estimate.high, 0)\]]]
}
// The interval of a difference of two shares, in points of 100. The sign stays, so a reader sees the direction.
#let points-interval(estimate) = {
  let signed(value) = (if value > 0 { "+" } else if value < 0 { "−" } else { "" }) + fixed(100 * calc.abs(value), 1)
  [#signed(estimate.mean) points \[#signed(estimate.low), #signed(estimate.high)\]]
}
#let duration(seconds) = if seconds < 0.001 { fixed(seconds * 1e6, 0) + " µs" } else if seconds < 1 {
  fixed(seconds * 1000, if seconds < 0.01 { 1 } else { 0 }) + " ms"
} else { fixed(seconds, 1) + " s" }

// The rows of a list of records that hold each value of `keys`.
#let where(rows, ..keys) = rows.filter(row => keys.named().pairs().all(((key, value)) => row.at(key) == value))
#let only(rows, ..keys) = where(rows, ..keys).first()

// Every run of a suite with an LLM, so that a reader sees the runs that the report does not use. `scores` maps a name of
// the headline of the log to the label of its column.
#let logged-runs(suite, scores) = {
  let events = read("../results/runs.jsonl").trim().split("\n").map(line => json(bytes(line))).filter(event => event.suite == suite)
  let names = events.map(event => event.run).dedup()
  figure(
    caption: [Every logged run of this suite, with its main scores. The report uses the last finished one.],
    table(
      columns: 2 + scores.len(), align: (left, left, ..scores.values().map(_ => right)),
      table.hline(), table.header([Day], [End], ..scores.values()), table.hline(),
      ..names.map(name => {
        let last = events.filter(event => event.run == name).last()
        (last.day, if last.event == "started" { "no end" } else { last.event }, ..scores.keys().map(key => {
          if key in last.headline { percent(last.headline.at(key)) } else { [–] }
        }))
      }).flatten(),
      table.hline(),
    ),
  )
}

// ---- Chart ------------------------------------------------------------------------------------------------------

// One panel of means with their intervals. A row is (label, estimate, whether it is EBaMl). EBaMl has the accent
// color and a bold label, so the color is never the only sign. `scale` is "linear" or "log".
#let panel(title, rows, low: 0, high: 1, ticks: (), scale: "linear", show-value: value => fixed(value, 2), label-width: 3.3cm, width: 100%) = {
  let place-of(value) = {
    let raw = if scale == "log" { calc.ln(value / low) / calc.ln(high / low) } else { (value - low) / (high - low) }
    calc.clamp(raw, 0.0, 1.0) * 100%
  }
  let row-height = 0.5cm
  block(width: width, breakable: false, {
    text(size: 9.5pt, weight: "bold", title)
    v(-0.4em)
    grid(
      columns: (label-width, 1fr, 1.35cm),
      column-gutter: 5pt,
      ..rows
        .map(((label, estimate, ours)) => {
          let color = if ours { accent } else { context-mark }
          (
            align(right + horizon, text(size: 8.5pt, weight: if ours { "bold" } else { "regular" }, label)),
            box(width: 100%, height: row-height, {
              for tick in ticks { place(left + top, dx: place-of(tick), line(angle: 90deg, length: row-height, stroke: 0.5pt + hairline)) }
              if estimate != none {
                let (from, to) = (place-of(estimate.low), place-of(estimate.high))
                place(left + horizon, dx: from, line(length: to - from, stroke: 1.5pt + color))
                place(left + horizon, dx: place-of(estimate.mean) - 3pt, circle(radius: 3pt, fill: color, stroke: 1pt + white))
              }
            }),
            align(left + horizon, text(size: 8.5pt, fill: rgb("#191919"), if estimate == none { [no result] } else { show-value(estimate.mean) })),
          )
        })
        .flatten(),
      [],
      box(width: 100%, height: 0.35cm, for tick in ticks {
        place(left + top, dx: place-of(tick) - 0.5cm, box(width: 1cm, align(center, text(size: 7.5pt, fill: quiet, show-value(tick)))))
      }),
      [],
    )
  })
}
