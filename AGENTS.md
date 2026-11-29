# Agents

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for `pupeno/ventris`. Before working with issues or specs, read `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical triage roles use their default label names. Before triaging or applying triage labels, read `docs/agents/triage-labels.md`.

### Domain docs

This repo is single-context: a root `GLOSSARY.md` and `docs/adr/`. Before exploring the codebase, read `docs/agents/domain.md`.

## Other

Read README.md to orient yourself, learn what checks to run, how to activate the environment, run commands, etc.

Order functions and methods outside in: high-level entry points and orchestration first, followed by the helpers they call, then lower-level details. A linear read should establish the big picture before the implementation details.

Before declaring a task finished, and before making commits, make sure all formatting and checks pass. Run tests only when necessary (comment changes don't affect tests))

## Devcontainer setup

Install tools, toolchains, and dependencies. Keep setup quick, safe to rerun, and clear about progress. Prefer cached image layers or Features for tools; use `postCreateCommand` for checkout-dependent installation. Reuse existing environments and caches.

Our workspace policy: builds, tests, benchmarks, and application startup are manual developer commands, including any hidden in install scripts. Keep them out of container lifecycle hooks. Follow the [official lifecycle reference](https://containers.dev/implementors/json_reference/#lifecycle-scripts) when choosing hooks.

## Runnable scripts

Give each standalone script an appropriate shebang (for example, `#!/usr/bin/env python` for Python) and set its executable bit with `chmod +x`. Show the direct invocation, such as `./script.py`. If the script needs a virtual environment, include activation in the once-per-shell setup.

## Presenting commands to the user

Separate setup (working directory, environment activation, persistent exports) from repeatable work in separately labeled code blocks. Distinguish once-per-environment preparation from once-per-shell setup; omit setup already satisfied. Keep command-specific environment assignments with the work command.

Put descriptions, prerequisites, and explanations outside code blocks. Snippets should contain only commands, without comments, so the copy button copies exactly what the user should run. Repeating work with shell history should not repeat setup.

## Running utilities

If a required command is missing, use a workaround to complete the task. Afterwards, report the missing tool so it can be added to devcontainer setup.
