---
description: "What to change in your code when you move to a new MAJOR version of EBaMl, with one section for each version."
---

# Migration guide

A new MAJOR version of EBaMl can break the public API. This page has one section for each MAJOR version, with the newest
first. Each section says what breaks and what to write instead. The page [Stability](stability.md) says what the
public API covers, and the [changelog](changelog.md) lists every change.

To stay on one MAJOR version, set an upper bound in your requirements:

```text
ebaml>=1.0.0,<2
```

Before you move to the next MAJOR version, run your tests with the newest release of your current one, and show each
deprecation warning as an error:

```bash
pytest -W error::DeprecationWarning
```

Each warning of EBaMl names the replacement and the release that removes the name.

## 1.0.0

Version 1.0.0 declares the public API. It breaks nothing of version 0.19.6, so you change no code when you move from
0.19.6.

If you move from an earlier version, read each entry of the [changelog](changelog.md) above your version that starts with
**BREAKING**. The entry names the replacement. These changes need an edit most often:

| Your version is below | Change |
| --- | --- |
| 0.19.2 | EBaMl does not run `baml generate` on its own. In a source checkout, run it after each change of a `.baml` file, or set `EBAML_AUTO_GENERATE_SDK=on`. |
| 0.18.4 | The MCP tools `get_graph`, `get_graph_image` and `list_bins` take `term`, not `feature`. The tool `describe_feature` is `describe_graph`. |
| 0.18.4 | `EBMDescription.failed_features` is `failed_terms`, and `FeatureFailure` is `TermFailure`. |
| 0.12.3 | `LocalFacts.counterfactual` is the list `LocalFacts.counterfactuals`. Its first item is the cheapest plan. |
| 0.6.9 | `describe_ebm` returns an `EBMDescription`. Read its field `text` for the string. |
| 0.6.7 | `describe_graph`, `describe_ebm` and `explain_instance` take one request object, for example `DescribeEBMRequest(ebm)`. |
