# Contributing

Start with the [core documentation](docs/en/index.md) and [Cookbook](docs/en/cookbook/index.md). Discuss substantial changes to public APIs,
judgment semantics or artifact formats before implementing them.

## Development setup

Create a feature branch from `main` for your pull request. To reproduce the
release, check out the `v0.1.0` tag. In an isolated Python environment:

```bash
python -m pip install -e '.[dev,serve,reproduce]'
python scripts/check_quality.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m pytest
```

The quality checks use Ruff lint/format and a basic Pyright gate for configuration and Record interfaces. Maintainer hooks use Python 3.11; install them with `pre-commit install`. CI checks formatting without rewriting files.

Tests use tiny random models and constructed data on CPU. They do not require
downloaded weights or datasets. The `reproduce` extra is needed by tests for
external dataset builders. Run the [quickstart](docs/en/quickstart.md) when changing
the installed-package workflow, and verify packaged resources when changing templates
or the registry.

## Implementation conventions

- Keep judgment semantics in `judgments/`, metrics in `evaluate/`, and defaults
  that affect results in `config.py`. Recipes should state experimental settings.
- Keep training, calibration and evaluation roles separate. Never use
  `eval_only` labels to fit a model or calibrator.
- Bind artifacts to their verified base content. Historical artifacts must
  remain explicitly unverified when their original identity is unavailable.
- Preserve consistent task routing between Record and HTTP prediction, including
  observable calibration fallback behavior.
- Add focused regression tests for changed behavior. New readouts and judgment
  types need shape tests; equivalent implementations need numerical comparisons.

Users can import their own data without changing the registry. Adding a reusable
built-in dataset requires a pinned source revision, converter, license and terms
in `src/metiscraft/data/registry.yaml`. Do not submit labels derived from Jev or
TypeSafe API outputs.

## Documentation and review

With `docs/requirements.txt` installed, run the following checks. The last step
creates two offline previews at `build/preview/en/index.html` and
`build/preview/en/interactive.html`. The Chinese previews are under `zh`.

```bash
python scripts/build_docs.py
python scripts/check_docs.py
python scripts/check_examples.py
python scripts/check_public_surface.py --site build/documentation/site
PYTHONPATH=src python docs/cookbook/src/recipe_reference.py --check
python scripts/preview_docs.py
```

Maintain the language pairs declared in `docs/public-pages.json`. The site root opens in Simplified Chinese.
Use `src/metiscraft/templates/quickstart/README.md` as the command source for the
exported quickstart. Keep documented commands aligned with the actual CLI, and
distinguish software checks from evidence about model quality. Keep internal development plans and progress notes out of public pull requests. Keep machine-specific information out of public files.

Write commit messages in English, starting with an imperative verb. A pull
request should explain the behavior change, relevant checks and material
limitations. Keep experimental claims tied to recorded runs. The default branch and release artifacts contain user-facing material.

## License

The code is licensed under [Apache-2.0](LICENSE). By submitting a contribution,
you agree to license it under Apache-2.0. Dataset and model licenses remain separate.
