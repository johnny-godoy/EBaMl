---
description: "What the public API of EBaMl covers, what can change in any release, and which classes you can extend with a promise."
---

# Stability

EBaMl follows [Semantic Versioning](https://semver.org/). A breaking change of the public API needs a new MAJOR version.
The [changelog](changelog.md) marks each break with **BREAKING**, and the [migration guide](migration.md) says what to
change in your code.

## What the public API covers

| Part | Where it is listed |
| --- | --- |
| The Python names that `ebaml` exports: the names in `ebaml.__all__`. | [API reference](api.md) |
| The names and the argument schemas of the tools of the MCP server. | [MCP server](mcp.md) |
| The flags of the commands `ebaml-mcp` and `ebaml-chat`. | [MCP server](mcp.md) |
| The functions of `baml_sdk` that the files of `baml_src/` declare, with their classes. The helpers of `baml_src/tests/` are not part of it. | The files of `baml_src/` |

Import each Python name from `ebaml`:

```python
from ebaml import describe_ebm
```

## What can change in any release

- The submodules, such as `ebaml.local.costs`, and each name in them that `ebaml` does not export. An exported name can
  move to another submodule.
- `ebaml.benchmark`. The benchmark of this repository uses it.
- The wording of the prompts, the text that an LLM writes and the events of the log.

Python does not stop you from importing these names. If you do, pin the version of `ebaml`.

## How a name leaves the public API

1. A MINOR release deprecates the name. The name works as before the release, and each use emits a `DeprecationWarning`
   that names the replacement and the release that removes the name. The changelog has a `Deprecated` entry, and the
   documentation marks the name as deprecated.
2. The next MAJOR release, or a later one, removes the name. The [migration guide](migration.md) has a section for it.

Python shows a `DeprecationWarning` only for code in `__main__` and in tests. To see each one, run Python with
`-W default::DeprecationWarning`.

## Extend a class

You can subclass each class that Python lets you subclass. EBaMl adds no check that stops you. The difference is the
promise that you get:

| Class | Promise |
| --- | --- |
| `Audience`, `Layperson`, `DataScientist` | Your subclass works in each release of a MAJOR version. See [Your own audience](local-explanations.md#your-own-audience). |
| `MipBackend`, `ProgramBackend` | A class with their methods works in each release of a MAJOR version. See [Your own solver backend](local-explanations.md#your-own-solver-backend). |
| Every other class, such as `Edit`, `Selection`, `Constraint`, `Decision`, `CostStrategy` or `CoveringSolver` | The use of the class is stable. The methods that a subclass must write, and the types that they receive, can change in any release. |

If you extend a class of the last row, pin the version of `ebaml` and test your subclass before you upgrade.
