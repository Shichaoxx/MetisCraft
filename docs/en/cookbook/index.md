# Cookbook

Inspect a recorded support decision, train a model on a CPU or examine a reproduction run. Follow the [installation guide](../installation.md) before starting a training tutorial.

## Tutorials { #choose-a-starting-point }

<div class="start-grid cookbook-paths" markdown="1">

<div markdown="1">

### Customer routing { #01--see-a-decision }

Follow a customer message through two decisions, with the full request, recorded response and evaluation evidence.

[Open the recorded example](decision.md) →

</div>
<div markdown="1">

### CPU training { #02--run-your-first-model }

No GPU or weight download. Use a tiny random model to learn training, calibration, evaluation and HTTP calls.

[Start the CPU tutorial](first-model.md) →

</div>
<div markdown="1">

### Custom tasks { #03--bring-your-own-task }

Replace the labels and pretrained base, then produce an artifact you can load, evaluate and serve.

[Use your labeled data](own-task.md) →

</div>
</div>

## Experiment recipes and results { #from-a-question-to-an-application }

Start with the question you want to ask. Open an experiment for its data, training commands, results and limitations, or download the YAML. The 12 recipes span eight groups with different training conditions.

[Paired experiments only](?evidence=paired#recipes) · [Inspect errors by class](../serving.md#report) · [Compare four readouts](../jevlike/index.md#readout-lab)

<div id="recipes" data-recipe-index="">
<form hidden="hidden" aria-label="Filter training recipes">
  <label>Task<select name="task">
    <option value="">All</option>
    <option value="choice">Choice</option>
    <option value="noul">Yes/no</option>
    <option value="score">Ordinal</option>
    <option value="multi_label">Multi-label</option>
  </select></label>
  <label>Readout<select name="readout">
    <option value="">All</option>
    <option value="answer_token">Answer token</option>
    <option value="list">Scalar · list</option>
    <option value="pairs">Scalar · pairs</option>
    <option value="pointer">Pointer</option>
  </select></label>
  <label>Evidence<select name="evidence">
    <option value="">All</option>
    <option value="task">Task run</option>
    <option value="paired">Paired retraining</option>
    <option value="reproduction">Accuracy reproduction</option>
    <option value="control">Size comparison</option>
    <option value="historical">Historical run</option>
  </select></label>
  <button type="reset">Reset</button>
  <output aria-live="polite" data-empty="No recipes match. Try fewer filters or reset." data-count="Showing {n} of 12 recipes"></output>
</form>
<ul role="list">
  <li data-recipe="banking77_support" data-task="choice noul" data-readout="list" data-evidence="task">
    <div><a href="../../../recipes/banking77_support/README_en.md">Customer routing</a><small>Two decisions per message</small></div>
    <div>Scalar · list<small>Choice / Yes/no</small></div>
    <span>Task run</span>
    <a href="../../../recipes/banking77_support/qwen3-0.6b-base_candidate-scalar.yaml" download="banking77_support_qwen3-0.6b-base_candidate-scalar.yaml" aria-label="Download Customer routing Scalar · list recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77" data-task="choice" data-readout="answer_token" data-evidence="task">
    <div><a href="../../../recipes/banking77/README_en.md">Banking77</a><small>77 fixed intents</small></div>
    <div>Answer token<small>Choice</small></div>
    <span>Task run</span>
    <a href="../../../recipes/banking77/qwen3-0.6b-base_answer-token.yaml" download="banking77_qwen3-0.6b-base_answer-token.yaml" aria-label="Download Banking77 Answer token recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77" data-task="choice" data-readout="list" data-evidence="task">
    <div><a href="../../../recipes/banking77/README_en.md">Banking77</a><small>77 fixed intents</small></div>
    <div>Scalar · list<small>Choice</small></div>
    <span>Task run</span>
    <a href="../../../recipes/banking77/qwen3-0.6b-base_candidate-scalar.yaml" download="banking77_qwen3-0.6b-base_candidate-scalar.yaml" aria-label="Download Banking77 Scalar · list recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="clinc150" data-task="choice" data-readout="list" data-evidence="task">
    <div><a href="../../../recipes/clinc150/README_en.md">CLINC150</a><small>150 intents and a null option</small></div>
    <div>Scalar · list<small>Choice</small></div>
    <span>Task run</span>
    <a href="../../../recipes/clinc150/qwen3-0.6b-base_candidate-scalar.yaml" download="clinc150_qwen3-0.6b-base_candidate-scalar.yaml" aria-label="Download CLINC150 Scalar · list recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="boolq" data-task="noul" data-readout="answer_token" data-evidence="task">
    <div><a href="../../../recipes/boolq/README_en.md">BoolQ</a><small>Yes or no from a passage</small></div>
    <div>Answer token<small>Yes/no</small></div>
    <span>Task run</span>
    <a href="../../../recipes/boolq/qwen3-0.6b-base_answer-token.yaml" download="boolq_qwen3-0.6b-base_answer-token.yaml" aria-label="Download BoolQ Answer token recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="sst5" data-task="score" data-readout="answer_token" data-evidence="task">
    <div><a href="../../../recipes/sst5/README_en.md">SST-5</a><small>Five sentiment levels</small></div>
    <div>Answer token<small>Ordinal</small></div>
    <span>Task run</span>
    <a href="../../../recipes/sst5/qwen3-0.6b-base_answer-token.yaml" download="sst5_qwen3-0.6b-base_answer-token.yaml" aria-label="Download SST-5 Answer token recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="go_emotions" data-task="multi_label" data-readout="list" data-evidence="historical">
    <div><a href="../../../recipes/go_emotions/README_en.md">GoEmotions</a><small>Rerun pending after prior correction</small></div>
    <div>Scalar · list<small>Multi-label</small></div>
    <span>Historical run</span>
    <a href="../../../recipes/go_emotions/qwen3-0.6b-base_candidate-scalar.yaml" download="go_emotions_qwen3-0.6b-base_candidate-scalar.yaml" aria-label="Download GoEmotions Scalar · list recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="tev1" data-task="choice score" data-readout="answer_token" data-evidence="reproduction">
    <div><a href="../../../recipes/tev1/README_en.md">Tev1 · 4B</a><small>Both accuracy checks passed</small></div>
    <div>Answer token<small>Choice / Ordinal</small></div>
    <span>Accuracy reproduction</span>
    <a href="../../../recipes/tev1/qwen3.5-4b_chat-completion.yaml" download="tev1_qwen3.5-4b_chat-completion.yaml" aria-label="Download Tev1 · 4B Answer token recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="tev1" data-task="choice score" data-readout="answer_token" data-evidence="control">
    <div><a href="../../../recipes/tev1/README_en.md">Tev1 · 2B</a><small>Only main accuracy passed</small></div>
    <div>Answer token<small>Choice / Ordinal</small></div>
    <span>Size comparison</span>
    <a href="../../../recipes/tev1/qwen3.5-2b_chat-completion.yaml" download="tev1_qwen3.5-2b_chat-completion.yaml" aria-label="Download Tev1 · 2B Answer token recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77_jevlike" data-task="choice" data-readout="answer_token" data-evidence="paired">
    <div><a href="../../../recipes/banking77_jevlike/README_en.md">Tev1 · 0.6B</a><small>Candidate edits · chat template</small></div>
    <div>Answer token<small>Choice</small></div>
    <span>Paired retraining</span>
    <a href="../../../recipes/banking77_jevlike/tev1.yaml" download="banking77_jevlike_tev1.yaml" aria-label="Download Tev1 · 0.6B Answer token recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77_jevlike" data-task="choice" data-readout="pairs" data-evidence="paired">
    <div><a href="../../../recipes/banking77_jevlike/README_en.md">JevForge · 0.6B</a><small>Candidate edits · independent scores</small></div>
    <div>Scalar · pairs<small>Choice</small></div>
    <span>Paired retraining</span>
    <a href="../../../recipes/banking77_jevlike/jevforge.yaml" download="banking77_jevlike_jevforge.yaml" aria-label="Download JevForge · 0.6B Scalar · pairs recipe YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77_jevlike" data-task="choice" data-readout="pointer" data-evidence="paired">
    <div><a href="../../../recipes/banking77_jevlike/README_en.md">Kev · 0.6B</a><small>Candidate edits · option ends</small></div>
    <div>Pointer<small>Choice</small></div>
    <span>Paired retraining</span>
    <a href="../../../recipes/banking77_jevlike/kev.yaml" download="banking77_jevlike_kev.yaml" aria-label="Download Kev · 0.6B Pointer recipe YAML">YAML ↓</a>
  </li>
</ul>
</div>

Recipes require a [sealed local base](../training.md). The main branch uses a deduplicated calibration split for Banking77. Paired retraining also requires the [matching source](../compatibility.md#source-features). For release 0.1.0, start with the CPU tutorial above.

## Three comparisons to inspect { #comparisons }

**What changes with the readout?** On 3,080 [Banking77](../../../recipes/banking77/README_en.md) test messages, answer tokens and the scalar list reached 92.8% and 92.7% accuracy. The historical runs had different input length limits. Check which calibration split each run used when comparing TF-IDF, frozen BERT and fully tuned BERT.

**Does rewording an option change the answer?** In the [paired experiment](../../../recipes/banking77_jevlike/README_en.md), each message has an original question and five edits. The JevForge readout retrained in MetisCraft went from 926 to 785 correct out of 959 after paraphrasing. All three retrained readouts used the same base. Two author-released checkpoints were evaluated separately.

**How much can two similar accuracy figures hide?** The [Tev1 4B reproduction](../reproductions/tev1.md) got 873/1,000 correct on the main set, compared with 880/1,000 for the original. Their answers differed on 54 questions. The report covers transfer results, the single seed and missing training history.

[Readout and calibration practices](../best-practices.md) · [Modeling principles](../principles.md) · [Five-minute tensor walkthrough](../tensor-analysis/walkthrough.md)

<div class="cookbook-guide" data-metis-theme="light" data-metis-light-src="../../visuals/figures/metis-guide-chibi.webp" data-metis-light-full-src="../../visuals/figures/metis-guide-chibi.png" data-metis-dark-src="../../visuals/figures/metis-guide-night.webp" data-metis-dark-full-src="../../visuals/figures/metis-guide-night.png" data-metis-light-alt="Metis in a flower-trimmed beret, reading a star atlas" data-metis-dark-alt="Metis in a star-embroidered dress, looking up from her atlas" markdown="1">

<figure class="cookbook-avatar"><a data-metis-full href="../../visuals/figures/metis-guide-chibi.png" target="_blank" rel="noopener" aria-label="View Metis's illustration in a new tab"><img data-metis-portrait loading="lazy" decoding="async" src="../../visuals/figures/metis-guide-chibi.webp" alt="Metis in a flower-trimmed beret, reading a star atlas" width="160" height="160"></a></figure>

<div class="cookbook-guide-copy" markdown="1">

## Metis’s note on experiment logs { #metis--your-guide }

Open `report.md` in the run directory after training. For the same metrics in machine-readable form, look in `eval/metrics.json`.

</div>
</div>

## Manual and reference { #reference-when-you-need-it }

- [Installation](../installation.md) and [supported scope](../limitations.md).
- [Runtime, interface and artifact compatibility](../compatibility.md).
- [Record JSONL and dataset manifests](../data.md).
- [Base preparation and recipe settings](../training.md).
- [Prediction, HTTP and task routing](../serving.md).
- [Recipe field reference](../recipe-reference.md) and [Concepts & Tensors](../tensor-analysis/index.md).

[中文](../../zh/cookbook/index.md)
