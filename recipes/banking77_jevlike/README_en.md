# Same message, different choices

Reproduce three JevLike readouts in MetisCraft. Each model sees the original question and five edits of the same message. The comparison checks whether the model stays correct and whether it follows the right description to a different option ID.

## Readouts and training

| Reproduction | MetisCraft recipe | Choice scoring |
|---|---|---|
| Tev1 | [Answer tokens](tev1.yaml) | Put JSON in the chat template, train on the answer letter and EOS, and read the candidate-letter logits at inference. |
| JevForge | [Independent candidate scalars](jevforge.yaml) | Encode candidates separately. Score each end marker with a shared 1024 → 1024 → 1 MLP. Train with cross-entropy plus a Brier term weighted by 0.5. |
| Kev | [Pointer head](kev.yaml) | Use one causal sequence per question. Project the final decision marker and each option end to 256 dimensions, then score scaled dot products. Train with candidate cross-entropy. |

The three recipes share a pinned Qwen3-0.6B-Base, LoRA rank 16, seed 42, an effective batch of 16 and two epochs. Each recipe uses the project's readout, prompt format and corresponding training objective with the shared experiment base and data. The Kev recipe uses ordinary causal attention for one question. Scalar pairs process each candidate in its own forward row. Multi-question packing and shared caches belong to the respective upstream runtimes. [Tev1 request format](https://github.com/togethercomputer/tev1/blob/1dde7782382c9f49d627153759b8d1deab426ce0/examples/decide.py) · [JevForge source](https://github.com/zwliJay/jev-forge/tree/039badbafc242b4f8105a59e27f789320efe6e9c/jevforge) · [Kev source](https://github.com/jaredpalmer/kev/blob/37cb2f6155afec1054de2cc78dfd7c7dd24a956d/kev/model.py)

## Paired test

The benchmark uses 24 Banking77 intents across cards, cash withdrawals, and transfers or top-ups. It uses 1,152 messages for training, 165 for calibration, 204 for development and 959 deduplicated messages for test. Option IDs are sampled at random and the descriptions provide their meaning. Training uses the canonical descriptions. Paraphrases appear only in test. Banking77 intent labels map to the current option ID according to its description. [Authored option descriptions](intents.yaml) · [Banking77 source and attribution](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6)

| Version | Edit | Correct ID |
|---|---|---|
| Original | One correct option, two within-domain distractors and one cross-domain distractor | Original ID |
| Reordered | Rotate all four options | Original ID |
| New distractors | Replace three distractors in place | Original ID |
| Expanded | Append two within-domain distractors to the original four | Original ID |
| Paraphrased | Rewrite all four descriptions | Original ID |
| Criteria swapped | Exchange the correct description and one distractor's description at the original IDs and positions | Follows the correct description |

Each version contains 959 questions, for 5,754 decisions total. The summary records the number correct by version, the number correct on both the original and a specified edit, and the number of messages correct on all six versions. Every version reuses its original message, question instruction and group.

## Results

Every cell counts correct messages out of 959. The first three rows use the MetisCraft training recipes. The last two use the authors' PyTorch scoring paths and published checkpoints, with their respective training histories. [Per-version metrics, paired counts and file hashes](results.json)

| Model | Original | Reordered | New distractors | Expanded | Paraphrased | Criteria swapped | All six correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tev1 · MetisCraft | 922 | 916 | 923 | 890 | 833 | 917 | 787 |
| JevForge · MetisCraft | 926 | 925 | 920 | 903 | 785 | 926 | 752 |
| Kev · MetisCraft | 915 | 909 | 909 | 875 | 810 | 918 | 752 |
| JevForge-0.8B · Released | 807 | 806 | 813 | 755 | 627 | 804 | 524 |
| Kev-0.6B · Released | 890 | 899 | 896 | 848 | 779 | 898 | 714 |

- **Paraphrasing caused the largest drop.** The five models lost between 9.3 and 18.8 percentage points from their original accuracy. On `banking77:test:2840`, the customer asks to activate a card. All five select `route_09` before the swap and correctly follow the description to `route_11` after it. When the activation description says “Enable spending with the newly received plastic,” all five choose the lost-card option.
- **Net accuracy hides individual failures.** Tev1 went from 922 to 923 when all three distractors changed. It lost 20 originally correct decisions and gained 21. Under the criteria swap the three MetisCraft reproductions stayed correct on 912/922, 925/926 and 903/915 of their originally correct messages, respectively.
- **Independent candidate scoring can be checked directly.** The JevForge reproduction's raw logits match by ID on every reorder. Its only changed answer is a tie resolved by input order. When options were added, shared logits match on all 719 pairs evaluated in the same forward batch. Across batches the maximum absolute difference reaches 0.594. Putting that case and both edits in one batch removes the difference. [Paired metrics and rerun evidence](results.json)

The three reproductions each use one seed and the same splits for these 24 intents. The results cover edited candidate sets for this particular text choice task. The released checkpoints have separate training histories, and the available records leave their overlap with these public messages unverified. Paraphrases provide a direct target for a subsequent training and evaluation round. The reorder and expansion cases also expose tie-breaking and batch sensitivity. [Pinned JevForge-0.8B checkpoint](https://huggingface.co/AndeyTait/JevForge-0.8B/tree/5ca7c0861a0d9b72629a7bc40130a8f154c4840f) · [Pinned Kev-0.6B checkpoint](https://huggingface.co/jaredpalmer/kev-0.6b/tree/dece6dba8d43f0f7ded45e9f5b9df12474d90843)

## Reproduce

Use this source checkout. Prepare and seal `Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd` under `models/qwen/qwen3-0.6b-base-da87bfb6` using the training guide. The pinned `model.safetensors` has SHA-256 `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`. [Local weight preparation](../../docs/en/training.md#prepare-a-local-pretrained-base) · [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)

```bash
export METISCRAFT_DATA_ROOT="$PWD/data"
export METISCRAFT_MODELS_ROOT="$PWD/models"
export METISCRAFT_RUNS_ROOT="$PWD/runs"
metiscraft data prepare banking77
python -m recipes.banking77_jevlike.prepare --data-root "$METISCRAFT_DATA_ROOT"
for method in tev1 jevforge kev; do
  metiscraft train "recipes/banking77_jevlike/$method.yaml"
done
```

Set `TEV1_RUN`, `JEVFORGE_RUN` and `KEV_RUN` to the output directories printed by the training commands. The comparison checks message IDs, option order and gold labels before pairing each prediction. [Dataset builder](prepare.py) · [Comparison runner](compare.py)

```bash
python -m recipes.banking77_jevlike.compare --data-root "$METISCRAFT_DATA_ROOT" \
  --run "tev1=$TEV1_RUN" --run "jevforge=$JEVFORGE_RUN" --run "kev=$KEV_RUN" \
  --output "$METISCRAFT_RUNS_ROOT/paired-choice.json"
```

For the released weights, run `python -m recipes.banking77_jevlike.run_released` with `--method`, `--data-root`, the pinned `--checkpoint` and `--source-dir`, and a new `--output-dir`. Kev also takes `--base-path` pointing to the sealed Qwen base. The runner checks upstream source and weight hashes, uses the authors' PyTorch scoring paths, and compares the prompt tokens on the first 24 questions. Add a released prediction file to the comparison with `--predictions NAME=PATH`. [Released-model runner](run_released.py)
