---
description: Install the agent skill that ships with EBaMl, so that a coding agent writes correct code with the library.
---

# Agent skill

EBaMl ships an [agent skill](https://agentskills.io): a folder of instructions that a coding agent, such as Claude Code,
Codex or Cursor, reads when it works with the library. The skill tells the agent which function fits a task, which calls
cost money, which mistakes are common and what each explanation allows it to claim.

The skill is part of the package, so it always describes the version that you installed.

## Install the skill

Install EBaMl in the virtual environment of your project first. Then run
[library-skills](https://pypi.org/project/library-skills/) in the root of the project:

```bash
uvx library-skills --claude --skill ebaml --no-tool-skill   # for Claude Code
uvx library-skills --skill ebaml --no-tool-skill            # for an agent that reads .agents/skills
```

The command makes a link from the skills directory of the project to the installed package. When you upgrade EBaMl, the
agent reads the skill of the new version.

If you do not use `library-skills`, make a copy. Repeat it after each upgrade of EBaMl:

```bash
mkdir -p .claude/skills
cp -r "$(python -c 'import ebaml, pathlib; print(pathlib.Path(ebaml.__file__).parent)')/.agents/skills/ebaml" .claude/skills/
```

## Use the skill

The agent reads the skill on its own when a task needs EBaMl. For example, ask: "Explain why the model rejected this
applicant, and do not suggest a change of the age." In Claude Code, you can also type `/ebaml`.

## What the skill holds

| File | Content |
| --- | --- |
| `SKILL.md` | The choice of the function, the rules that hold everywhere, and a short example for each task. |
| `references/llm-calls.md` | Providers, options, errors, the async form, and tests with no LLM. |
| `references/local-explanations.md` | The guarantee of each fact, regressors, recourse and audiences. |
| `references/editing.md` | Selections, edits, constraints, the effect on data, and the review before a save. |

Each Python example of the skill runs as a test of EBaMl.

## The skill and the MCP server

The skill helps an agent that writes code. The [MCP server](mcp.md) gives an agent one fitted model through tools, and
the agent writes no code. You can use both.
