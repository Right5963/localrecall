# Contributing to localrecall

Contributions are welcome — bug reports, feature ideas, and PRs.

## Development setup

```bash
pip install -r requirements.txt
python -m py_compile server.py graph_builder.py   # quick syntax check
python server.py                                   # run locally
```

## Guidelines

- Keep the server dependency-light and fully local (no required external API calls).
- Match the existing style; run a syntax check before opening a PR.
- For new retrieval behavior, describe the expected effect on precision/recall in the PR.
- One focused change per PR.

## Reporting issues

Open an issue with: what you expected, what happened, your OS / GPU / Python version,
and a minimal repro if possible.

## Good first contributions

- Translate the remaining Japanese source comments to English.
- Add a small evaluation script comparing hybrid vs dense-only retrieval.
- Add configuration examples for non-Obsidian note layouts.
