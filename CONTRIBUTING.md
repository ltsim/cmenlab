# Contributing to cmenlab

Contributions are welcome. Use GitHub issues to report bugs or propose changes, and pull requests to submit code, tests, or documentation.

## Setup

Requires Python 3.11 to 3.15 and [`uv`](https://github.com/astral-sh/uv).

```bash
uv sync --all-groups
```

## Checks

All of these must pass before a change is merged:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

## Issues

- Search existing issues before opening a new one.
- Use the bug report or feature request template in `.github/ISSUE_TEMPLATE/`.
- Keep the issue focused on one problem and give it a concise, descriptive title (`fix: ...` for bugs, `feat: ...` for feature requests).
- For bugs, include a minimal reproduction, the full traceback or wrong output, and your environment.
- Do not report security vulnerabilities in a public issue; use the repository's private vulnerability reporting under the GitHub **Security** tab instead.

## Branches and commits

- Branch from `main` using `<type>/<short-description>`, for example `feat/add-metric` or `fix/zero-division-guard`. Use lowercase letters and hyphens.
- Follow [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <summary>`, with the scope optional. Common types are `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, and `chore`.
- Write the summary in the imperative mood, lowercase, with no trailing period. Mark breaking changes with `!` before the colon and a `BREAKING CHANGE:` footer.
- Keep commits and pull requests small and focused.
- Never commit secrets (`.env` files, tokens).

## Pull requests

- Open the pull request against `main` and fill out `.github/PULL_REQUEST_TEMPLATE.md`.
- Use a Conventional Commits title, matching the issue or commit format.
- Link issues using GitHub closing keywords such as `Closes #123`, `Fixes #123`, or `Resolves #123` so they close automatically when the pull request is merged. Use `Refs #123` for related issues that should stay open.
- Open the pull request as a draft while work is in progress, and mark it ready for review once the checks pass.
- Describe what changed, how it was checked, and any public API, documentation, or changelog updates.

## Guidelines

- Keep changes small and focused: reuse what `cmenpy`, `menzoo`, numba, `opfunu-core`, `enoppy-core` and `tsp-core` already provide.
- Optimizers are `@cm.template` classes with `@cm.precompile` kernels; register them in `ALGORITHM_REGISTRY` (see `examples/custom_algorithm.py`).
- New behaviour needs a test in `tests/`. Keep the `1e-12` guards against division by zero.
- Code, docstrings (Google style) and documentation are written in English.
- Update `README.md` / `docs/` and `CHANGELOG.md` when the public API changes.

See [`AGENTS.md`](AGENTS.md) for the repository layout and the notes for AI coding assistants.
