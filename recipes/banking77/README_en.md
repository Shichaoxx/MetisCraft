# Banking77

Online banking intent classification: select one of 77 intents for a customer message. The recipes share data splits and evaluation definitions, comparing answer tokens with scalar-list. Their max_length values differ: 1,024 for answer tokens, 768 for scalar-list; this is not a strict readout-only ablation.

| Item | Details |
|---|---|
| Registry name | `banking77` |
| Upstream | [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77) @ `18469841` |
| License | CC-BY-4.0; attribution required; trained artifacts retain applicable upstream terms |
| Judgment type | Choice |
| Current splits | `rev-18469841-calib-v2`. Train 8,988, calib 471, dev 537, test 3,080. Calib and dev are hash partitions of upstream train. Test uses upstream test. |

## Recipe

| Recipe | Readout | Tuning | Effective batch | Epochs | Learning rate (LoRA / head) |
|---|---|---|---|---|---|
| [`qwen3-0.6b-base_answer-token.yaml`](qwen3-0.6b-base_answer-token.yaml) | ① Answer token | LoRA r=16 | 16 | 2 | 2e-4 / 1e-3 |
| [`qwen3-0.6b-base_candidate-scalar.yaml`](qwen3-0.6b-base_candidate-scalar.yaml) | ③ Scalar head (list layout) | LoRA r=16 | 16 | 2 | 2e-4 / 1e-3 |

## Run

```bash
metiscraft data prepare banking77
metiscraft train recipes/banking77/qwen3-0.6b-base_answer-token.yaml
metiscraft train recipes/banking77/qwen3-0.6b-base_candidate-scalar.yaml
```

## 0.2.0 batch inference

On 2026-12-19, both recipes ran for 1,124 training steps each on one RTX 3090. Each used 471 calibration records from `rev-18469841-calib-v2` for temperature fitting. The environment used PyTorch 2.8.0+cu128, Transformers 5.24.1 and PEFT 0.22.0.

| Readout | Test accuracy | Throughput (records/s) | Peak inference memory (MiB) | Median cold load (s) |
| --- | ---: | ---: | ---: | ---: |
| Answer token | 92.50% | 36.42 → 48.66 | 1,878 → 1,319 | 18.50 → 23.25 |
| Candidate scalar (list) | 93.18% | 42.61 → 57.11 | 1,777 → 1,297 | 17.99 → 18.35 |

Arrows compare [`3858671`](https://github.com/Shichaoxx/MetisCraft/commit/3858671ca2253bd7866d405c7b3425690c66ce5d) with the 0.2.0 candidate using identical weights and calibration per readout. The [benchmark](../../scripts/benchmark_inference.py) alternated versions for five rounds each on 3,080 test records, with batches of eight and 64 warmup records. Timing spans input reading through final JSONL output, with cold loads measured separately. Decisions and raw scores matched on every record. The geometric mean of the two median throughput ratios was **1.34×**, below the script’s 1.50× target.

## Recorded results

The two Qwen runs below used `rev-18469841`. Two of its 473 calibration messages also appear in test. Data preparation now excludes these messages before temperature fitting and records their IDs in `manifests/dedup_report.json`. Train, dev and test files have identical SHA-256 hashes across the two versions.

### ① Answer token: `qwen3-0.6b-base_answer-token.yaml`

Run `20261105-074726-8a84f136`; commit `85fd8ac` (untracked files present; tracked code matched the commit); data `rev-18469841`; 1× RTX 3090; 1,124 steps, 59 minutes; choice temperature 1.17.

**test**, Choice (n=3,080)

| Method | Accuracy | macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|
| Model | 0.928 | 0.928 | 0.307 | 0.114 | 0.024 |
| Model + temperature | 0.928 | 0.928 | 0.298 | 0.113 | 0.009 |
| Prior | 0.013 | 0.000 | 4.384 | 0.988 | 0.006 |

**dev**, Choice (n=537)

| Method | Accuracy | macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|
| Model | 0.896 | 0.879 | 0.453 | 0.163 | 0.044 |
| Model + temperature | 0.896 | 0.879 | 0.427 | 0.160 | 0.033 |
| Prior | 0.019 | 0.000 | 4.303 | 0.986 | 0.001 |

### ③ Scalar head: `qwen3-0.6b-base_candidate-scalar.yaml`

Run `20261105-043310-e809a40e`; commit `42b013c`; data `rev-18469841`; 1× RTX 3090; 1,124 steps, 38 minutes; choice temperature 1.33.

**test**, Choice (n=3,080)

| Method | Accuracy | macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|
| Model | 0.927 | 0.927 | 0.302 | 0.115 | 0.025 |
| Model + temperature | 0.927 | 0.927 | 0.280 | 0.114 | 0.011 |
| Prior | 0.013 | 0.000 | 4.384 | 0.988 | 0.006 |

**dev**, Choice (n=537)

| Method | Accuracy | macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|
| Model | 0.899 | 0.892 | 0.391 | 0.155 | 0.047 |
| Model + temperature | 0.899 | 0.892 | 0.354 | 0.151 | 0.034 |
| Prior | 0.019 | 0.000 | 4.303 | 0.986 | 0.001 |

ECE uses 15 equal-width bins: top-1 probability for choice/score and affirmative probability for each noul/multi_label candidate. Temperatures are fitted only on calib. The prior baseline uses training-set label frequencies without reading the input.

## Open-source discriminative classifiers

With the same 77 intents available for every message, how much accuracy do the Qwen recipes gain over classifiers with a fixed set of labels? The controls receive only the customer message. The word TF-IDF model extracts unigrams and bigrams and trains logistic regression on them. The frozen BERT model feeds mean-pooled final-layer representations of the non-padding tokens to logistic regression. The fully fine-tuned BERT model trains its encoder and classification head for five fixed epochs and uses the final epoch. The implementations use [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) and [Hugging Face BERT](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594).

**Test set, 3,080 messages.** The paired values show the raw and temperature-scaled metrics. All three controls used seed 42 and 471 separate calibration messages. Dev and test were used for evaluation only.

| Method | Correct | Accuracy | Macro-F1 | NLL before / after | ECE before / after |
|---|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 2,732 | 88.70% | 0.8876 | 0.7534 / 0.4236 | 0.2676 / 0.0193 |
| Frozen BERT + logistic regression | 2,706 | 87.86% | 0.8784 | 0.4433 / 0.4471 | 0.0149 / 0.0181 |
| Fully fine-tuned BERT | 2,835 | 92.05% | 0.9204 | 0.4243 / 0.3315 | 0.1201 / 0.0150 |

On the same test set the historical answer-token and scalar-list Qwen runs got 2,857 and 2,856 correct, respectively, 22 and 21 more than fine-tuned BERT. The archive provides aggregate metrics. Paired analysis of this single-seed difference requires the historical predictions. The three new controls retain individual predictions. Fine-tuned BERT alone got 194 examples right in its comparison with TF-IDF, while TF-IDF alone got 91 right. For example, message `banking77:test:2` concerns a card that was ordered and had not arrived. TF-IDF predicted a transfer missing at the recipient, while fine-tuned BERT correctly predicted card arrival. Both classifiers predict a fixed set of intents. Runtime changes to candidate sets or descriptions require a separate evaluation.

Temperature scaling decreased test NLL for TF-IDF and fine-tuned BERT, and increased it slightly for frozen BERT. The report retains both sets of metrics. An independent SciPy and scikit-learn calculation agreed on all 3,617 TF-IDF dev and test predictions. The maximum absolute difference across accuracy, macro-F1, NLL, Brier and 15-bin ECE was below `1.2e-16`. [Run summaries and file hashes](baseline_results.json) · [Historical Qwen metrics](../../docs/reports/20261105-v0.1/src/data/acceptance.json)

### Reproduce the controls

Run from this checkout with PyTorch installed. The BERT commands also accept `--device cpu`. Each output records the ordered labels, split hashes, temperature and predictions for every dev and test message. [Evaluation runner](run_baselines.py) · [Feature extractors and linear classifier](baseline_models.py) · [BERT fine-tuning](finetune_bert.py)

```bash
python -m pip install -e . 'scikit-learn>=1.4'
metiscraft data prepare banking77 --data-root ./data
hf download google-bert/bert-base-uncased \
  config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors \
  --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --local-dir ./data/bert-base-uncased
python recipes/banking77/run_baselines.py --method tfidf --data-root ./data \
  --output ./runs/banking77/tfidf.json
for method in bert bert-finetune; do
  python recipes/banking77/run_baselines.py --method "$method" --device cuda \
    --model-path ./data/bert-base-uncased --data-root ./data --output "./runs/banking77/$method.json"
done
```

## External comparisons

External numbers use different subsets and protocols; they provide context rather than a matched comparison.

- jebadiah 4B-v2: accuracy 0.700 and ECE 0.103 on a 300-question subset; see the [ecosystem matrix](../../docs/en/support-matrix.md).
