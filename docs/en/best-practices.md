# Choosing and diagnosing recipes

These observations come from recorded single-GPU Qwen3-0.6B recipes. Each recipe defines its conditions and original metrics. Use them to design comparisons and diagnose failures; they are not cross-task performance guarantees.

## Choose a readout

- Evaluate answer tokens for fixed answer spaces; every answer code must be a single token. [Banking77](../../recipes/banking77/README_en.md) reports accuracy 0.928 / 0.927 for answer-token / scalar-list.
- Use scalar heads for multiple labels or changing candidate spaces. Default `list` and independent-candidate `pairs` have different visibility; see [tensor analysis](tensor-analysis/scalar-heads.md). Hold other data and training settings fixed when comparing them.
- Shuffling candidate order helps control positional cues; it does not prove that positional bias is eliminated. An untrained random scalar head is not a useful zero-shot classifier.

### Check whether the model follows candidate descriptions

Following the [paired experiment](../../recipes/banking77_jevlike/README_en.md), create variants of one message by changing one factor at a time. Keep all variants in the same held-out split. Use independent dev messages for tuning and reserve test variants for final evaluation.

| Edit | Gold label | Inspect |
|---|---|---|
| Reorder options | Keep the correct ID | Align raw scores by ID and isolate ties broken by order |
| Add distractors | Keep the correct ID | Check scores and probabilities separately. Extra options change the softmax denominator |
| Paraphrase descriptions | Keep the ID and verify the meaning manually | Count original successes lost after editing and original errors corrected |
| Exchange the correct description with a distractor, keeping IDs in place | Move the gold ID with the description | Check whether the answer follows the description to its new ID |

On 959 messages, the Tev1 readout retrained with MetisCraft got 923 right after distractor replacement, up from 922. Pairing the answers reveals 20 losses and 21 gains. The net change hides all 20 regressions. This was a single seed on a subset of 24 intents. [Counts by variant](../../recipes/banking77_jevlike/results.json) · [Compare readouts](jevlike/index.md#readout-lab)

## Objectives and data

- `objective.pos_weight` changes the prior scale of multi-label logits. Current inference subtracts recorded $\ln w$ before temperature scaling; [GoEmotions](../../recipes/go_emotions/README_en.md) distinguishes historical training from offline correction.
- `ordinal_soft` can represent adjacent-level structure, but the recorded SST-5 recipe has no matched objective comparison.
- Microbatches and gradient accumulation are normalized by the global question count; changing batches may still change randomness and the optimization trajectory.
- Pin source versions; retain licenses, terms, `group` and source rows. Fit temperatures on `calib`, select models on dev and evaluate on independent test data.

## Calibration and evaluation

| Observation | Check |
|---|---|
| High accuracy with unclear gain | Compare the training prior: customer urgency prior is 0.870, model 0.986 |
| ECE improves while the application objective worsens | Inspect NLL, Brier and task metrics together: SST-5 calibrated NLL 1.380→1.014, expected-score MAE 0.506→0.559 |
| Multi-label mean probability is too high | Check positive-weight correction and distribution differences; temperature alone cannot correct an offset |
| Out-of-scope requests are missed | Separate null precision / recall from in-scope accuracy: CLINC150 reports 0.971 / 0.765 / 0.959 |
| Calibration worsens after transfer | Retain raw probabilities and independent in-distribution evaluation; [Tev1](reproductions/tev1.md) includes an NLL deterioration example |

ECE uses 15 equal-width bins: top-1 probability for choice/score and affirmative probability for noul/multi_label. Low binned ECE does not establish reliability for every subgroup or after distribution shift.

## Measure memory and throughput

Fix the device, weights, tokenizer, input order, precision, truncation length and batch size. Log candidates per question and actual unpadded tokens. Scalar `pairs` can expand one question into several rows. Measure completed questions per second and report encoded rows per second separately.

Time loading and warm-up separately. For steady state, measure from reading JSONL through the last output write. Alternate variants on the same input and report the median over repeated runs, peak GPU memory and per-question decision differences. Report HTTP concurrency and P95 latency separately. Smaller microbatches can reduce peak memory. Gradient accumulation changes how often the optimizer steps during training. [Tuning and parallelism](training.md#finetuning)

## Traceable delivery

Run records preserve configuration, source revision and dirty state, environment, dataset/base identity, per-question outputs and calibration files. Associate claims with run IDs and state unverified parts. Random CPU tutorial scores are not model-quality evidence. Follow [your own task](cookbook/own-task.md) for the workflow and [Concepts & Tensors](tensor-analysis/index.md) for the computation.
