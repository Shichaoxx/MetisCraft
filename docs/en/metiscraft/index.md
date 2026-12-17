# MetisCraft manual

One support message can raise two questions. Which queue should handle it (`choice`)? Is it urgent (`noul`)? A single YAML recipe trains, calibrates and evaluates a model for both decisions. The resulting artifact accepts JSONL input and HTTP requests. [See the request and recorded response](../cookbook/decision.md)

<nav class="manual-start" aria-label="Choose a starting point">
  <a href="../cookbook/first-model.md"><small>New to MetisCraft</small>Run the CPU tutorial</a>
  <a href="../cookbook/own-task.md"><small>Labeled data ready</small>Train your own model</a>
  <a href="../serving.md"><small>Existing run</small>Load and predict</a>
</nav>

## Choose a command by input { #commands }

These commands use the **0.2.0rc1 source**. Prepare the inputs in the CPU tutorial directory. If you already have a run, set `RUN` to its path. Changing an option previews a command without executing it.

<div data-commands hidden></div>

| Available input | Action | Output |
| --- | --- | --- |
| `recipe.yaml` | `config check` verifies the recipe, data and local base | Dataset version, base hash and output root |
| `artifact/` and `records.jsonl` | [Predict in batches](../serving.md#streaming) with `--batch-size` | `predictions.jsonl` in input order |
| `artifact/` and a prepared dataset | [Evaluate and export](../serving.md#report) with `--output-dir dev-eval` | Aggregate metrics and per-split predictions for `report` |
| `eval/dev.predictions.jsonl` | [Inspect errors by class](../serving.md#report) without loading weights | `per_class` and `confusions` with support and error directions |

For editor completions, run `metiscraft config schema > recipe.schema.json` and associate the JSON Schema with recipe YAML. Run `config check` for cross-field constraints and local file checks.

## Installation and first run

Choose an environment in the [installation guide](../installation.md). Check the package with `metiscraft --version`. For a source checkout, also record `git rev-parse HEAD` since different commits can share a package version.

- **Release 0.1.0** supports answer tokens and scalar heads with list or independent candidate layouts. The [CPU tutorial](../cookbook/first-model.md) runs two training steps on a tiny random base to verify the workflow from data import to HTTP.
- **The main branch (0.2.0rc1)** also supports JevForge prompts and the Kev pointer head. The [paired experiment](../../../recipes/banking77_jevlike/README_en.md) relies on the matching source and local data preparation scripts. Use code and recipes from the same commit.

## Data, training and calibration

![One recipe from sealed inputs to a verified artifact and service](../../visuals/figures/atlas-system-lifecycle.en.svg)

[Light SVG](../../visuals/figures/atlas-system-lifecycle.en.svg) · [Dark SVG](../../visuals/figures/atlas-system-lifecycle.en.dark.svg)

| Step | Action | Check |
|---|---|---|
| 01 Define the task | Specify the question, candidates and labels in a [Record](../data.md) | Group questions from one message together and keep their own `id` and `task_id` |
| 02 Prepare data | Use `data prepare` for built-in data or `data import` for a local manifest | Run `data verify` and inspect labels and splits with `data show` |
| 03 Configure | [Prepare a base and recipe](../training.md), then review `config show` | Check paths, readout, length budget and tuning method |
| 04 Train and calibrate | The `train` command fits the model on `train` and temperature on `calib` | Keep the run configuration, data version and base identity |
| 05 Evaluate | Select on dev and use the independent test split after freezing the model | Compare model, temperature and prior metrics in `report.md`, then inspect individual predictions |

After importing data in the CPU tutorial workspace, inspect the configuration and two records without starting training.

```bash
metiscraft config show recipe.yaml
metiscraft data show quickstart --version synthetic-v1 --split train -n 2 --data-root ./data
```

`config show` resolves the recipe, overrides and paths. In the 0.2.0rc1 source, [`metiscraft config check recipe.yaml`](../training.md#preflight) also verifies the local data and base. Check available memory separately. Before a full run, check whether the tutorial's `train.max_steps` is still overriding the epoch budget. [Choose a tuning method](../training.md#finetuning) · [Recipe fields](../recipe-reference.md)

## Prediction and serving

Start from a run directory containing `artifact/`. Place `calibration/` alongside it so the loader can check that the calibration belongs to this artifact. [Model architecture and training artifacts](model-and-artifacts.md)

- **Batch files**  `metiscraft predict` returns JSONL in input order. Records cover all four judgment types, including multiple labels.
- **Python**  Load once with `Predictor.load`, then call `predict_records`. Inspect raw scores, probabilities, decisions and calibration fallback information for each row.
- **HTTP**  Install the `serve` extra and run `metiscraft serve`. The `/v1/systemone` endpoint accepts `noul`, `choice` and `score`. Multi-task models need a mapping from question names to training task IDs.

[Prediction commands and task mapping](../serving.md) · [Field semantics and Python example](../interfaces.md#predict-example) · [Concepts and tensors](../tensor-analysis/index.md)

## Troubleshooting { #troubleshooting }

| Symptom | Next check |
|---|---|
| The recipe rejects `pointer` or `jevforge` | Compare [version support](../compatibility.md#source-features) and check that code and recipe come from the same revision |
| An existing version or split overlap blocks import | Compare the manifest, input hashes and groups. Correct the splits and import a new version, keeping the old one intact |
| Inputs exceed the length limit or GPU memory runs out | Check that candidates fit, then reduce the microbatch size. Independent pairs expand each question into one sequence per candidate |
| A relocated base fails to load | Point `--base-path` to the identical sealed directory and check weights, tokenizer and provenance |
| Python and HTTP return different ordinal scores | Records return the most probable level index. HTTP returns the expected zero-based index. Compare task, candidate order and probabilities first |

## Reference

[Interface and artifact contracts](../interfaces.md) · [Runtime and compatibility](../compatibility.md) · [Limitations](../limitations.md) · [Changelog](../../../CHANGELOG.md)
