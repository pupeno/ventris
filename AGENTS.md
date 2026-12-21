# Agents

## README.md

Read the README for setup, commands and checks. Keep a development README short and focused on how to work with the project. Use examples that work across agents and models. Prefer short lists over long tables. Keep session notes and implementation details out.

## Temporary files

- Use the system `/tmp` for disposable examples, logs, screenshots and scratch work. Clean up your own files. Prefer showing changes through the Git diff.
- The repository’s `tmp/` belongs to the user. Leave existing files and directories untouched unless asked. Only add requested artifacts or uncommitted inputs that must survive a reboot.

## Runnable scripts

Give each standalone script an appropriate shebang (for example, `#!/usr/bin/env python` for Python) and set its executable bit with `chmod +x`. Show the direct invocation, such as `./script.py`. If the script needs a virtual environment, include activation in the once-per-shell setup.

## Presenting commands to the user

Separate setup (working directory, environment activation, persistent exports) from repeatable work in separately labeled code blocks. Distinguish once-per-environment preparation from once-per-shell setup. Omit setup already satisfied. Keep command-specific environment assignments with the work command.

Put descriptions, prerequisites, and explanations outside code blocks. Snippets should contain only commands, without comments, so the copy button copies exactly what the user should run. Repeating work with shell history should not repeat setup.

## Missing tools

If a required command is missing, use a workaround to complete the task. Afterwards, tell the user which tool was missing and why it was needed so they can add it to `.devcontainer/`.

## Markdown formatting

Match the file’s paragraph wrapping. If it uses one physical line per paragraph, keep that style even when a paragraph exceeds the code line-length limit. For new files, follow the closest comparable Markdown file.

## User questions

When the user asks a question, answer it. Make changes only if the user also asks for them. This includes questions about earlier decisions and reports of potential problems.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for `pupeno/ventris`. Before working with issues or specs, read `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical triage roles use their default label names. Before triaging or applying triage labels, read `docs/agents/triage-labels.md`.

### Domain docs

This repo is single-context: a root `GLOSSARY.md` and `docs/adr/`. Before exploring the codebase, read `docs/agents/domain.md`.

## Code organization

Order functions and methods outside in: high-level entry points and orchestration first, followed by the helpers they call, then lower-level details. A linear read should establish the big picture before the implementation details.

## Verification

Make sure formatting and checks pass before committing or reporting completion. Run tests when the change warrants them. Comment-only changes do not require tests.
