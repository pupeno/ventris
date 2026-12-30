# Agents

## README.md

Keep the README a short guide for developers working on the project. Include common commands and brief explanations. Leave out decision records, architectural details and work logs.

### Commands

Organize commands into separate sections in workflow order: **Initial setup**, **Development**, **Tests and checks** and **Benchmarks**. Omit sections that don't apply. Include only commands developers run manually.

Separate one-time setup, per-shell setup and repeatable work. Use headings only for groups of commands. Introduce each copyable block briefly, noting prerequisites and timing when useful. Warn about destructive effects immediately before the command. Update commands when workflows change.

## User files

The project’s `tmp/` belongs to the user. Never use it for scratch work or intermediate output, even if it already exists.

When the user explicitly requests a file that doesn’t belong in version control, save it in the project’s `tmp/` unless they specify another location. Put only the requested files there. Leave existing files and directories untouched unless asked to change them.

## Runnable scripts

Start each standalone script with a shebang for its interpreter and make it executable with `chmod +x`.

## Code organization

Order functions and methods from high-level orchestration to implementation details. Place helpers after the functions that call them, so reading a file from top to bottom reveals the big picture first.

## Agent skills

### Issue tracker

Track issues and specs in GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the five default triage labels. See `docs/agents/triage-labels.md`.

### Domain docs

Use a single-context layout with `GLOSSARY.md` and `docs/adr/` at the repository root. See `docs/agents/domain.md`.
