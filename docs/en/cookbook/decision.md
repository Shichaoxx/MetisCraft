# Understand a decision

A customer reports a stolen card and two unfamiliar payments. The message was written for this example. In the recorded response, the model selects the security team (`security`) from six queues. The `urgent` field gives the model’s probability of answering yes to “Could the customer lose money or access to their account if this message waits until tomorrow?”

You can compare the request and response below without installing MetisCraft. Section 3 reports accuracy on a separate set of 3,080 held-out messages. It measures how often the model’s answers match labels derived from Banking77 intents using a fixed mapping.

![From One Support Message to Dual Typed Decisions and Baseline Audit](../../visuals/figures/atlas-support-decision.en.svg)

[Light SVG](../../visuals/figures/atlas-support-decision.en.svg) · [Dark SVG](../../visuals/figures/atlas-support-decision.en.dark.svg)

## 1. Define the question and its answers

Download the complete [request JSON](../../examples/support-request.json) and [recorded response JSON](../../examples/support-response.json).

The `state` is the material to judge. Each named question defines its type and instructions. A `choice` question supplies an option ID and description for every possible answer; `noul` asks for the probability of yes.

This is the complete request recorded with the customer-routing example. The message was **written for the demonstration**. The six queue definitions are kept intact so that the output can be interpreted against the original answer space.

<div class="metis-wrap-code" markdown="1">

```json
{
  "model": "banking77_support",
  "state": "My card was stolen this morning and there are two payments on it that I did not make.",
  "questions": {
    "queue": {
      "type": "choice",
      "instructions": "Which support queue should handle this customer message?",
      "criteria": {
        "cards": "Ordering, delivering, activating, linking or replacing cards; PINs, card limits and card support.",
        "payments": "Card payments, cash withdrawals, refunds, fees, exchange rates and currencies.",
        "transfers": "Sending and receiving money, transfer status, cancellations and beneficiaries.",
        "top_up": "Topping up the account and problems with top-ups or deposits.",
        "account": "Identity verification, personal details, passcodes, age limits and closing the account.",
        "security": "Lost, stolen or compromised cards or phones, and transactions the customer does not recognise."
      }
    },
    "urgent": {
      "type": "noul",
      "instructions": "Could the customer lose money or access to their account if this message waits until tomorrow?"
    }
  }
}
```

</div>

The IDs `queue` and `urgent` let the caller match each answer to its question. Keep the option IDs and their meanings consistent with the data used to train the model.

## 2. Read the recorded response

The following response was produced by the trained Banking77-derived artifact from run `20261105-101057-30757bf7`. It is a recorded model output, not invented probabilities and not the output of the CPU tutorial.

```json
{
  "model": "metiscraft/banking77_support",
  "answers": {
    "queue": {
      "type": "choice",
      "choice": "security",
      "confidence": 0.9999995054983101,
      "probabilities": {
        "cards": 2.0465875752668956e-7,
        "payments": 2.8552732808090524e-7,
        "transfers": 1.3682393373337923e-9,
        "top_up": 1.1094860412756372e-9,
        "account": 1.8378789176297659e-9,
        "security": 0.9999995054983101
      }
    },
    "urgent": {
      "type": "noul",
      "noul": 0.9999314182034214
    }
  },
  "usage": {
    "input_tokens": 199,
    "output_tokens": 0
  }
}
```

| Field | How to read it |
|---|---|
| `answers.queue.choice` | The selected queue is `security`. |
| `answers.queue.probabilities` | A distribution over the same six IDs in the request. |
| `answers.queue.confidence` | The probability assigned to the selected queue. |
| `answers.urgent.noul` | The model's probability of answering yes to the urgency question. |
| `usage.output_tokens` | This recorded response reports no generated answer tokens; the structured result is built from model scores. |

The high probability describes this prediction. It does not by itself establish that the system is reliable. An application can use the two answers for routing and review, but a real escalation rule needs evaluation on the cases that application receives.

<aside class="metis-reading-note" data-metis-theme="light" data-metis-light-src="../../visuals/figures/metis-guide-chibi.webp" data-metis-light-full-src="../../visuals/figures/metis-guide-chibi.png" data-metis-dark-src="../../visuals/figures/metis-guide-night.webp" data-metis-dark-full-src="../../visuals/figures/metis-guide-night.png" data-metis-light-alt="Metis in a flower-trimmed beret, reading a star atlas" data-metis-dark-alt="Metis in a star-embroidered dress, looking up from her atlas" aria-label="Metis's reading tip" markdown="1">

<figure class="metis-reading-avatar"><a data-metis-full href="../../visuals/figures/metis-guide-chibi.png" target="_blank" rel="noopener" aria-label="View Metis's illustration in a new tab"><img data-metis-portrait loading="lazy" decoding="async" src="../../visuals/figures/metis-guide-chibi.webp" alt="Metis in a flower-trimmed beret, reading a star atlas" width="120" height="120"></a></figure>

<div class="metis-reading-copy" markdown="1">

<p class="metis-reading-title"><strong>Metis · Check, then compare</strong></p>

Match the response's option IDs to the request, then compare the held-out results below with the prior baseline. A confident answer to one message does not establish reliability.

</div>
</aside>

## 3. Check the result against a baseline

The same recorded run was evaluated on **3,080 held-out messages**, with one queue label and one urgency label per message. Labels were derived from Banking77 intents using a fixed mapping.

| Question | Model accuracy | Prior baseline accuracy | NLL before → after temperature fitting |
|---|---:|---:|---:|
| Queue | 97.8% | 24.7% | 0.102 → 0.087 |
| Urgency | 98.6% | 87.0% | 0.065 → 0.049 |

The prior baseline uses training-label frequencies and does not read the message. Its 87.0% urgency accuracy shows why model accuracy needs context. Temperature fitting used a separate calibration split; the NLL values above were measured on test data.

These results demonstrate a labeled public-data scenario, not a production deployment. Full criteria, recipe settings, metrics and run provenance are in the [customer-routing evidence](../../../recipes/banking77_support/README_en.md).

## 4. Choose the type your application needs

| Question you want to ask | Type | Result | HTTP support |
|---|---|---|---|
| Is this urgent? | `noul` | Probability of yes | Yes |
| Which queue should handle it? | `choice` | One choice and option probabilities | Yes |
| How strong is the sentiment, on ordered levels? | `score` | Probabilities over ordered levels | Yes |
| Which products are mentioned? | `multi_label` | Independent candidate probabilities | Use Record prediction |

## If an answer is hard to interpret

- **The option IDs do not match your UI:** check the request's full answer space and the labels used during training. Treat IDs as stable keys.
- **Confidence is high, but you do not know whether to trust it:** inspect held-out errors and calibration metrics; one response is not an evaluation.
- **Several tasks share one HTTP request:** map question names to the training task IDs as described in [task routing](../serving.md#route-tasks-consistently).

## Next step

Run the [CPU workflow](first-model.md) to learn the commands, or [bring your own task](own-task.md) if you already have labeled data and a prepared base model.

[中文](../../zh/cookbook/decision.md)
