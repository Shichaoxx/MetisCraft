# SystemOne decision models { #jevlike-decision-models }

> My card was stolen this morning and there are two payments on it that I did not make.

Before drafting a reply, the support desk has to decide **who should pick this up and how soon**. The [recorded response](../cookbook/decision.md) to this illustrative message selected `security` from six queues and gave urgency a probability of about 0.99993. That is one prediction. To measure routing reliability, evaluate a set of held-out messages.

[Compare four readouts](#readout-lab) · [Explore implementations](#community) · [Take the five-minute tensor tour](../tensor-analysis/walkthrough.md)

## Tasks and answer spaces

The [public System One interface](https://docs.typesafe.ai/api/system-one) accepts several named questions about the same material. We use **JevLike** for models that make judgments within a defined answer space. The computations here come from inspectable implementations. The architecture of the private service remains unknown.

| Decision | Question | What to measure |
| --- | --- | --- |
| Route a support request | `choice` picks a queue, optionally offering an out-of-scope answer | Routing accuracy and out-of-scope recall |
| Select an agent tool | `choice` picks an available tool or human review | Accuracy after reordering options or changing descriptions |
| Escalate a request | `noul` asks whether waiting until tomorrow could cause harm | Recall at a fixed false-alarm budget |
| Assess severity | `score` ranks severity on five ordered levels | Mean absolute error and large misses |
| Tag topics | `multi_label` asks which topics apply together | Per-label precision, recall and macro F1 |

**Start with the simplest method.** A date comparison can enforce a deadline. For fixed labels and ample examples, benchmark [TF-IDF and BERT](../../../recipes/banking77/README_en.md) first. When a request supplies its own options or criteria, try a model that reads those descriptions. Use a generator to draft an explanation. Provide an “insufficient information” option or a path to review. The application must still check tool permissions and arguments.

Put the message in `state` and turn each question into a Record with a stable ID. Tokenize the candidates. A backbone computes hidden vectors, then a **readout** picks the positions to score. A choice normalizes across the valid options of one question. Multiple labels get separate probabilities. Python and JSONL support all four types. HTTP accepts `choice`, `noul` and `score`. [Requests and answer spaces](../tensor-analysis/introduction.md) · [Interface reference](../interfaces.md)

## One question, four readouts { #readout-lab }

**How can Security lose probability while keeping the same score?** Start with Security and Payments, then select Add Cards. We use feature values of 2, 1 and 0.5 so you can follow the arithmetic. The measured prediction above is separate.

<div class="so-baseline" role="group" aria-label="Choice probabilities with scalar pairs at temperature 1">
  <div class="so-legend"><span>Security</span><span>Payments</span><span>Cards</span></div>
  <div class="so-strip"><b>Two</b><span style="width:73.1%">73.1%</span><span style="width:26.9%">26.9%</span></div>
  <div class="so-strip"><b>Three</b><span style="width:62.9%">62.9%</span><span style="width:23.1%">23.1%</span><span style="width:14%">14.0%</span></div>
  <p>Scalar pairs · Temperature 1. Security still scores 2, yet its probability falls by about 10 percentage points.</p>
</div>

<div class="systemone-lab" lang="en" hidden>
  <fieldset class="so-modes">
    <legend>Where do the scores come from?</legend>
    <label><input type="radio" name="so-mode" value="token"><span>Answer token</span></label>
    <label><input type="radio" name="so-mode" value="list"><span>Scalar list</span></label>
    <label><input type="radio" name="so-mode" value="pairs" checked><span>Scalar pairs</span></label>
    <label><input type="radio" name="so-mode" value="pointer"><span>Pointer</span></label>
  </fieldset>
  <div class="so-options">
    <label><input type="checkbox" id="so-swap">Swap the first two</label>
    <label><input type="checkbox" id="so-add">Add Cards</label>
    <label for="so-temperature">Temperature <output for="so-temperature"></output></label>
    <input type="range" id="so-temperature" min="0.5" max="2" step="0.25" value="1" aria-label="Temperature">
  </div>
  <div class="so-compute">
    <div>
      <p class="so-heading">Which options can a score use?</p>
      <div class="so-matrix" role="table" aria-label="Candidate visibility, 1 visible, 0 hidden"></div>
      <p class="so-key">Rows identify scores. Columns are option positions. 1 means visible.</p>
    </div>
    <div>
      <p class="so-heading" data-so-step></p>
      <p data-so-explain></p>
      <code data-so-shape></code>
      <code data-so-calc></code>
    </div>
  </div>
  <div class="so-result" aria-live="polite" aria-atomic="true">
    <div class="so-row"><span>Queue</span><span>Input x</span><span>Score z</span><span>Probability</span></div>
    <div data-so-rows></div>
    <div class="so-normalize">
      <p>Compute each weight w = exp((z − max z) / temperature). Divide Security’s weight by the sum of all weights.</p>
      <code data-so-probability></code>
    </div>
  </div>
  <p class="so-next"><a data-so-recipes href="../cookbook/index.md#recipes">See matching recipes →</a>　<a href="../metiscraft/index.md#commands">Check a local recipe</a></p>
</div>

With scalar pairs at temperature 1, Security scores 2 throughout. Adding Cards increases the denominator from 1.368 to 1.591, bringing Security **from 73.1% to 62.9%**. Switch to scalar list and swap the first two options. Security can now see Payments and its score rises to 2.25. Change just the temperature. Which column changes?

<details class="so-formulas" markdown="1" open>
<summary>Reproduce the four calculations</summary>

In the diagram, `T`, `D` and `V` denote sequence length, hidden width and vocabulary size. Let \(x_i\) be the feature for option \(i\), starting at 1, and \(S=\sum_i x_i\). Each example uses a deliberately simple rule for arithmetic. A trained model learns the parameters.

| Readout | Where a model reads | Teaching score |
| --- | --- | --- |
| Answer token | Project the last prompt position to the vocabulary and gather valid codes | \(x_1+S/4\) for the first slot and \(x_i\) elsewhere |
| Scalar list | Apply one shared head to each option end in a causal row | \(x_i+\sum_{j<i} x_j/4\) |
| Scalar pairs | Score separate question-option rows and group by question | \(x_i\) |
| Pointer | Take a scaled dot product of the final query and each option key | With one-dimensional query \(S/2\) and key \(x_i\), the score is \(Sx_i/2\) |

A choice uses \(p_i=\exp(z_i/\tau)/\sum_j\exp(z_j/\tau)\). For scalar pairs after adding Cards, the probability of Security is \(e^2/(e^2+e^1+e^{0.5})\). Increasing a positive temperature \(\tau\) flattens the distribution while preserving rank.

</details>

[Shapes and notation](../tensor-analysis/notation.md) · [Run the probability calculation](candidate-scores.md) · [Trace the implementation](../tensor-analysis/walkthrough.md)

## Methods and open-source implementations

<span id="community"></span>

Choose a mechanism and follow the links to the input layout, weight shapes and forward pass. **Retrained** means we trained a corresponding architecture in MetisCraft. **Upstream run** means we separately evaluated released weights. A source or documentation review establishes the mechanism alone.

<div class="so-index" lang="en">
  <div class="so-filter" hidden>
    <label for="so-filter">Show</label>
    <select id="so-filter">
      <option value="all">All entries</option>
      <option value="token">Answer tokens</option>
      <option value="scalar">Scalar scores</option>
      <option value="pointer">Pointers</option>
      <option value="structured">Slots and joint schemas</option>
      <option value="encoder">Encoders and rerankers</option>
      <option value="tools">Frameworks and data</option>
      <option value="trained">Trained with MetisCraft</option>
      <option value="released">Upstream weights evaluated</option>
    </select>
    <output for="so-filter"></output>
  </div>
  <ul>
    <li data-match="token trained"><a href="tev1.md">Tev1-4B</a><span>Vocabulary letters and EOS supervision</span><small>Accuracy reproduced</small></li>
    <li data-match="scalar trained"><a href="../tensor-analysis/scalar-heads.md">MetisCraft</a><span>Read each candidate end in a shared row</span><small>Support model trained</small></li>
    <li data-match="scalar trained released"><a href="jevforge.md">JevForge</a><span>Independent rows and a shared scalar head</span><small>Retrained · upstream run</small></li>
    <li data-match="pointer trained released"><a href="kev.md">Kev</a><span>Final query scored against option ends</span><small>Retrained · upstream run</small></li>
    <li data-match="token pointer tools"><a href="../tensor-analysis/architectures-structured.md">JevAny</a><span>Pointer and direct-token paths</span><small>Mechanism reviewed</small></li>
    <li data-match="token"><a href="../tensor-analysis/architectures-token.md#jebadiah">jebadiah</a><span>Select vocabulary weight rows before projection</span><small>Mechanism reviewed</small></li>
    <li data-match="token"><a href="../tensor-analysis/architectures-token.md#hmm">Hmm</a><span>Letter columns at training, separate serving path</span><small>Mechanism reviewed</small></li>
    <li data-match="structured"><a href="../tensor-analysis/architectures-token.md#d3">d3</a><span>Fixed slots and bidirectional attention</span><small>Mechanism reviewed</small></li>
    <li data-match="structured"><a href="../tensor-analysis/architectures-token.md#d3-ultra">d3-ultra</a><span>Reuse prefix state across question branches</span><small>Mechanism reviewed</small></li>
    <li data-match="structured"><a href="../tensor-analysis/architectures-token.md#mammoth-1">mammoth-1</a><span>Gather slot scores from the vocabulary head</span><small>Mechanism reviewed</small></li>
    <li data-match="structured"><a href="../tensor-analysis/architectures-structured.md">Clef</a><span>Field interaction and joint scoring</span><small>Mechanism reviewed</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md#gliclass">GLiClass</a><span>Bidirectional text and label encoding</span><small>Mechanism reviewed</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md#gliner2">GLiNER2</a><span>Read label states with a shared classifier</span><small>Mechanism reviewed</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md#open-jev">Open-Jev student</a><span>Sentence vectors and fixed classes</span><small>Mechanism reviewed</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md#setfit">SetFit</a><span>Two-stage classification</span><small>Mechanism reviewed</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md">Qwen3 Reranker</a><span>Compare yes and no per pair</span><small>Mechanism reviewed</small></li>
    <li data-match="tools"><a href="../support-matrix.md#projects">ms-swift · Unsloth</a><span>Decision training and inference interfaces</span><small>Frameworks</small></li>
    <li data-match="tools"><a href="../support-matrix.md#projects">tasksource-jev · Open-Jev</a><span>Training data and source terms</span><small>Data</small></li>
    <li data-match="tools"><a href="../support-matrix.md#projects">typed-decisions</a><span>Held-out evaluation with soft teacher labels</span><small>Evaluation only</small></li>
  </ul>
</div>

[Model architecture atlas](../tensor-analysis/architectures.md) · [Pinned versions, licensing and support](../support-matrix.md)

## Comparing methods and checking results

**Which scores move after one edit?** Change `green` to `red` in the second option and inspect [saved scores for three readouts](../tensor-analysis/readout-comparison.md#candidate-edit). Compare [six variations of 959 Banking77 messages](../../../recipes/banking77_jevlike/README_en.md) to separate reordering, changing distractors and paraphrasing. The upstream runs used JevForge-0.8B and Kev-0.6B. The Kev-4B chapter covers architecture.

**What can similar accuracy hide?** The [Tev1 4B reproduction](../reproductions/tev1.md) got 873/1,000 main questions right versus 880/1,000 upstream. They chose different answers on 54 questions. One seed on public development items offers limited evidence for transfer. Calibration can worsen negative log likelihood on another distribution even when accuracy holds steady.

To check your own data, [prepare a labeled task](../cookbook/own-task.md), fit temperature on a separate calibration set and report task and probability metrics on held-out examples. [Best practices](../best-practices.md) · [Training and calibration](../training.md)
