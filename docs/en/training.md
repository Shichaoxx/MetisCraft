# Train, calibrate and evaluate

A recipe selects the dataset version, local base, readout, fine-tuning method,
loss and evaluation splits. `metiscraft train` runs the sequence and records its
configuration and artifacts. Start with the exported [quickstart](quickstart.md)
recipe before adapting it to a real task.

## Prepare a local pretrained base

Training requires a local directory containing weights, configuration, tokenizer,
`SOURCE.json` and `SHA256SUMS`. A Hub model ID alone is not sufficient. Select a
model compatible with your Transformers version, and pin its full repository
commit before downloading it into a new directory.

The following example must be edited with your selected repository and commit.
It downloads weights; it is not part of the offline quickstart.

```python
import json
import re
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from metiscraft.data.store import write_sha256sums
from metiscraft.modeling.identity import capture_identity

repo = "REPLACE_WITH_MODEL_REPOSITORY"
revision = "REPLACE_WITH_FULL_40_CHARACTER_COMMIT"
if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
    raise ValueError("Set revision to the model repository's full commit hash")

destination = Path("models") / "my-base" / revision
if destination.exists():
    raise FileExistsError(f"Use a new model version directory: {destination}")
snapshot_download(repo_id=repo, revision=revision, local_dir=str(destination))
download_metadata = destination / ".cache" / "huggingface"
if download_metadata.is_dir():
    shutil.rmtree(download_metadata)
(destination / "SOURCE.json").write_text(
    json.dumps({"channel": "huggingface", "repo": repo, "revision": revision}, indent=2)
    + "\n",
    encoding="utf-8",
)
write_sha256sums(destination)
print(capture_identity(destination)["sha256"])
```

The example removes only Hugging Face's local download metadata inside the
freshly created destination, before sealing it. Apply that step only to this
new download directory. Do not rerun downloads or remove files inside a sealed
model version; prepare a new version instead.

Locally generated hashes detect later changes; they do not independently prove
that downloaded bytes are authentic upstream releases. Compare against upstream
checksums or attestations when available. Preserve the actual source and license
information, and finish all preparation before sealing a model directory.

The loader checks actual weights, tokenizer and configuration bytes against the
manifest. It also rejects model files omitted from that manifest and symbolic
links. New artifacts bind this content identity: rewriting `SHA256SUMS` after
changing a base does not make it match an existing artifact. Identical files may
be moved to a new directory; use `--base-path` or `Predictor.load(..., base_path=...)`
to select the new location. See [base relocation](serving.md#move-a-base-directory).

## Configure the recipe

For the dataset from [the data guide](data.md), these are the sections to adapt
in the exported recipe; replace the commit placeholder with the same pinned value:

```yaml
task: support
data:
  dataset: support
  version: labeled-v1
model:
  base: my-base/REPLACE_WITH_FULL_40_CHARACTER_COMMIT
  dtype: fp32
  max_length: 512
  finetune:
    kind: lora
    r: 8
    alpha: 16
readout:
  kind: candidate_scalar
train:
  epochs: 1
  batch_size: 4
  lr: 0.00005
  bf16: false
calibrate:
  method: temperature
  split: calib
eval:
  splits: [dev, test]
paths:
  data_root: data
  models_root: models
  runs_root: runs
```

These settings illustrate the interface, not a tuned recipe. When adapting the
quickstart, remove its `train.max_steps: 2` for a full training run. Choose memory,
precision and training settings appropriate to your base and hardware. Relative
paths are resolved from the working directory.

| Readout | Suitable judgments | Mechanism |
|---|---|---|
| `answer_token` | `noul`, `choice`, `score` | Reads option-code logits at the answer position |
| `candidate_scalar` | All four types | Scores candidate representations with a learned head |
| `pointer` | Text `choice` | Scores the dot product of the decision and option-end projections |

The `chat_json` prompt and full-vocabulary `completion` loss require
`answer_token`. Training supports linear and cosine learning-rate schedules.
`model.max_length` bounds the complete model input. Completion training reserves
one token for the appended answer code. EOS is a target. Plain prompts shorten
the state to fit. The `chat_json`, `jevforge` and `kev` styles reject overlength inputs.
The JevForge and Kev styles are exercised in the paired choice recipe. [Recipe reference](recipe-reference.md) · [Paired choice experiment](../../recipes/banking77_jevlike/README_en.md)

```bash
metiscraft config show recipe.yaml
metiscraft train recipe.yaml
```

Dotted overrides are accepted, for example `metiscraft train recipe.yaml train.lr=1e-4`.
The model fits only `train`; temperature fits only `calib`; evaluation uses
`dev`, `test` or `eval_only`. Calibration does not guarantee reliable probabilities
after a distribution shift.

Epochs count complete micro-batches, including a rounded-up fractional epoch. The last accumulation step uses the remaining micro-batches rather than borrowing from the next epoch. `max_steps` overrides epochs and counts optimizer updates. The artifact records consumed micro-batches and sample presentations, including any distributed-sampler padding. Input and resolved configurations are saved separately; `recipe_sha256` remains the input identity.

## Preflight checks { #preflight }

MetisCraft 0.2.0 adds `config check`. In the CPU tutorial workspace, run these commands after `prepare.py` and `data import`. The second uses the same dotted overrides as `config show` to change the microbatch size for this check without editing the recipe.

```bash
metiscraft config check recipe.yaml
metiscraft config check recipe.yaml train.batch_size=2
```

The command checks dataset hashes, split roles and input overlap, verifies the base content identity and requires a configured run root. On success, stdout contains JSON with `dataset`, `base_sha256` and `runs_root`. The resolved configuration hash goes to stderr. It reads sealed files to compute hashes without downloading or loading the model. Check write access, free space and GPU memory separately. On release 0.1.0, use `config show` and `data verify` to inspect configuration and dataset files separately.

## Choose tuning and parallelism { #finetuning }

| `model.finetune.kind` | What updates | When to use it |
|---|---|---|
| `lora` | Adapters and trainable readout heads | Adapt the base with fewer trainable parameters. Keep the original base to reload it |
| `full` | All active base and head parameters | Compare against LoRA when memory permits. Save the full model |
| `frozen` | Only the added scalar or pointer head | Test how well fixed representations separate classes. Freezing an answer-token model leaves no trainable parameters |

Release 0.2.0 adds two combinations for text choice. JevForge uses `candidate_scalar`, `layout: pairs` and `prompt.style: jevforge`. Kev uses `pointer`, `layout: list` and `prompt.style: kev` with five distinct single-token markers in the tokenizer. [Version support](compatibility.md#source-features) · [Three working recipes](../../recipes/banking77_jevlike/README_en.md)

For two processes on one host, check device availability, memory for both copies of the model and shared output paths first. Each process handles its own microbatch. The main process writes the artifact, calibration and evaluation report.

```bash
torchrun --standalone --nproc-per-node 2 -m metiscraft train recipe.yaml
```

A full update targets `batch_size × grad_accum × process count` questions. With four questions per process, two accumulation steps and two processes, each full update covers 16 questions. The last step uses the actual count. Include sampler padding when comparing runs across process counts. [Distributed lifecycle](compatibility.md)

## Read evaluation results { #evaluation }

Compare the model with the training prior on dev, then inspect how temperature scaling affects NLL, Brier, ECE and task metrics. Reserve the independent test set for the frozen configuration. With `RUN` and the local data from the CPU tutorial, this command evaluates an existing artifact.

```bash
METISCRAFT_DATA_ROOT="$PWD/data" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
  metiscraft eval "$RUN/artifact" quickstart --version synthetic-v1 --split dev
```

Check each metric's denominator. Accuracy or F1 can be `null` if there are no confirmed hard labels. Inspect hard-label coverage and soft-target metrics in that case. [Calibration examples and diagnostics](best-practices.md)

From the v0.2.0 source checkout, compare the same split in two runs. The tool checks
dataset manifests, question order, candidates and supervision before reporting metrics by
judgment, calibration method and denominator. Deltas are candidate minus baseline.
Undefined metrics retain their reasons.

```bash
python scripts/compare_runs.py "$BASELINE_RUN" "$CANDIDATE_RUN" --split dev
```

## Inspect the run

| Output | What it records |
|---|---|
| `config.yaml`, `config.sha256` | Resolved recipe and configuration identity |
| `git.json`, optional `git.diff`, `env.json` | Source checkout or package version, changes and environment |
| `data.json`, `model.json` | Dataset version, manifests and base content identity |
| `train_log.jsonl` | Training steps and losses |
| `artifact/` | Adapter or model, readout, metadata, checksums and license notice |
| `calibration/` | Temperatures linked to this artifact |
| `eval/`, `report.md` | Per-question predictions, aggregate metrics and readable report |

Reload the result through [Predictor or the HTTP service](serving.md).

[中文](../zh/training.md)
