---
hide:
  - toc
---

<div class="home-hero" markdown="1">
<div class="home-intro" id="a-toolkit-for-jevlike-models" markdown="1">

<p class="home-eyebrow">Decision models &amp; tools · Second edition preview</p>

# *Metis*

A customer reports a stolen card. Which team should take the case, and does it need urgent attention? Follow the model’s decision, look up the tools or run the experiment yourself.

<nav class="home-actions" aria-label="Main sections">
  <a href="jevlike/index.md"><strong lang="en">SystemOne</strong><span>Model research</span></a>
  <a href="metiscraft/index.md"><strong lang="en">MetisCraft</strong><span>Developer manual</span></a>
  <a href="cookbook/index.md"><strong lang="en">Cookbook</strong><span>Experiments</span></a>
</nav>

[0.1.0 release](https://github.com/Shichaoxx/MetisCraft/releases/tag/v0.1.0) · [Installation](installation.md)

</div>
<div class="home-specimen" markdown="1">

## Start with a recorded decision

<blockquote lang="en">My card was stolen this morning and there are two payments on it that I did not make.</blockquote>

<svg class="choice-readout" viewBox="0 0 335 156" role="img" aria-label="Of six support queues, the model chose security."><use href="../visuals/figures/choice-readout.svg#readout"></use></svg>

<dl class="specimen-decisions">
  <dt>Who should handle it?</dt><dd>The security team</dd>
  <dt>Is it urgent?</dt><dd>The model says yes</dd>
</dl>

<div class="specimen-caption" markdown="1">

The message was written for this example. Both answers come from the routing model’s recorded response. [Inspect the request and response](cookbook/decision.md)

</div>

<details class="specimen-probabilities"><summary>Recorded probabilities</summary>
<dl><dt>queue.confidence</dt><dd>0.9999995054983101</dd><dt>urgent.noul</dt><dd>0.9999314182034214</dd></dl>
</details>

</div>
</div>

## Inside a SystemOne decision { #understand-the-computation }

How does the routing model pick one of six queues? [Tasks and answer spaces](tensor-analysis/introduction.md) traces a training example and a recorded prediction. [Candidate scores and probabilities](jevlike/candidate-scores.md) works through two questions by hand. The [architecture atlas](tensor-analysis/architectures.md) shows where different implementations read their scores.

[Try four readouts](jevlike/index.md#readout-lab) · [Browse open implementations](jevlike/index.md#community)

## Tasks supported by MetisCraft { #typed-judgments-recorded-evidence }

Use yes/no, choice, ordered score and multiple labels through Python or batch prediction. HTTP `/v1/systemone` supports the first three.

[Recipes and results](limitations.md) · [Data format](data.md) · [Train and calibrate](training.md) · [Predict and serve](serving.md)

With CPU PyTorch installed in a separate environment, export a self-contained tutorial.

```bash
python -m pip install 'metiscraft[serve]==0.1.0'
metiscraft init my-first-judge
```

[Continue the CPU tutorial](cookbook/first-model.md) · [Source and release differences](metiscraft/index.md)

![One Recipe: Sealed Inputs, Hash-Bound Artifacts and Guarded Serving](../visuals/figures/atlas-system-lifecycle.en.svg)

[Light SVG](../visuals/figures/atlas-system-lifecycle.en.svg) · [Dark SVG](../visuals/figures/atlas-system-lifecycle.en.dark.svg) · More system &amp; evidence plates: [Worked support decision](cookbook/decision.md) · [Tev1-4B reproduction audit](reproductions/tev1.md#results-against-the-original)

## Cookbook tutorials { #choose-your-next-step }

<div class="home-paths" markdown="1">

- [Understand a decision](cookbook/decision.md) — Inspect all six queue probabilities and the separate urgency prediction.
- [Run your first model](cookbook/first-model.md) — Complete a CPU example without downloading weights.
- [Bring your own task](cookbook/own-task.md) — Replace the data and base model, keeping the same training and serving path.

</div>

## Can a model recognize a reworded option? { #paired }

Keep all 959 messages unchanged and edit only the options. When descriptions were paraphrased, the Tev1 readout went from 922 correct to 833. Compare that with reordering or adding distractors.

<div class="home-study" data-paired-results hidden></div>

Each recipe used the same Qwen3-0.6B-Base with one seed in MetisCraft. Prompts and training objectives differed too. [Paired comparisons and limitations](../../recipes/banking77_jevlike/README_en.md)

## Tev1 4B reproduction

[On the same 1,000 questions, how did 54 different choices add up to just seven fewer correct answers?](jevlike/tev1.md#seven-fewer-correct-answers-54-different-selections)

<div class="home-results" markdown="1">
<div markdown="1">

### Main decisions

**87.3%**

873 of 1,000 correct · Original Tev1 **88.0%**

</div>
<div markdown="1">

### Policy transfer

**99.33%**

298 of 300 correct · Original Tev1 **100%**

</div>
</div>

Both predeclared accuracy checks passed on the same public development questions with a single seed. The original training history is unavailable, and calibration can worsen negative log-likelihood.

[Reproduction record and limits](reproductions/tev1.md) · [Training recipe](../../recipes/tev1/README_en.md)
