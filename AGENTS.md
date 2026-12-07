# Project working rules

These rules apply to work in `azure-mlops-project`.

## Implementation approach

- Implement only the phase the user has requested. Do not start later phases or add their scaffolding early.
- Keep the solution simple, practical, and suitable for production. Prefer clear functions and straightforward control flow over unnecessary classes or design patterns.
- Use beginner-friendly Python and explain each implementation in plain language, including what it does and why it is needed.
- Do not modify working code unnecessarily. Avoid duplicate code and comments that merely restate the code.
- Use environment variables for configuration. Never put passwords, API keys, tokens, or other secrets in source files.

## Naming conventions

- Use `snake_case` for Python files, functions, variables, and configuration keys.
- Use `PascalCase` for Python classes when a class is needed.
- Choose descriptive names that make each value's purpose clear; avoid unexplained abbreviations.
- Use clear, consistent names for datasets, metrics, and model artifacts.

## Minimal project structure

- Keep the number of files and folders small. Every file must have a clear purpose tied to the active phase.
- Do not create application code, deployment configuration, or placeholder files before their phase is requested.
- Prefer extending an existing file over adding a second file with overlapping responsibility.
- Do not add generated data, model artifacts, credentials, or local environment files to version control.

## Testing guidelines

- Add appropriate tests for behavior introduced in the active phase; keep tests focused and easy to understand.
- Test important data assumptions, chronological split behavior, feature leakage boundaries, metric calculations, and pipeline behavior as applicable to that phase.
- Keep tests deterministic and runnable locally where practical. Do not require Azure resources for local tests.
- Explain what the tests cover and report which checks were run.

## Security guidelines

- Never hardcode or commit secrets. Read credentials and endpoints from environment variables or an appropriate secret store.
- Validate external inputs and avoid logging secrets or sensitive data.
- Use least-privilege identities and access when cloud deployment is introduced.
- Keep local configuration and generated artifacts out of source control when they may contain sensitive or machine-specific data.

## Azure cost control

- Prefer local development and local tests before using Azure services.
- Do not create, change, or delete Azure resources unless the user has explicitly approved that cloud action.
- Before any approved provisioning, explain the resources, likely cost drivers, and cleanup approach in beginner-friendly language.
- Avoid always-on or oversized resources. Shut down or remove approved temporary resources when they are no longer needed, following the user's instructions.
- Do not place credentials or subscription-specific secrets in Terraform, Helm values, workflow files, or documentation.

## Phase and communication rules

- Work on one phase at a time and stay within its stated scope.
- Explain each implementation in beginner-friendly language so the user can understand and discuss it in a technical interview.
- At the end of a phase, summarize the files changed, the behavior added, and the checks performed. Clearly identify any next phase as future work and wait for the user's request before starting it.
