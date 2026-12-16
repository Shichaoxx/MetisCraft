"""Turn decision records into token sequences.

Every prompt is assembled from separately tokenised segments, so the position of
each candidate's last token is known exactly and nothing merges across segments.
Only the state segment is truncated when a sequence is too long.

Answer-token readout (①)::

    Input:
    <state>

    Question: <query>

    Options:
    A: <option>
    ...
    Answer:
    <code>          <- logits of the code tokens are read at the last position

With ``prompt.style: chat_json`` the same readout takes the question as one JSON payload,
``{"state": ..., "question": ..., "options": [{"label": "A", "key": ..., "description":
...}, ...]}``, in a user turn (after an optional system turn) of the tokenizer's chat
template with thinking off; levels are lettered like options, and the answer is the
letter at the start of the assistant turn. This is the format Tev1 trains on.

Candidate-scalar readout (③), list layout: the shared prefix is followed by one
segment per candidate; each candidate is scored from the hidden state of its last
token. The pairs layout builds one sequence per candidate instead.

The JevForge choice prompt marks the end of each independent candidate row.
The Kev choice prompt marks each option end and the shared decision position.
"""

from __future__ import annotations

import json
import re
import string
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache, partial
from itertools import product
from typing import Any

from metiscraft.config import PromptConfig
from metiscraft.data.contract import NULL_OPTION_ID, Option, Record

NULL_OPTION = Option(id=NULL_OPTION_ID, text="None of the above")
YES, NO = "yes", "no"
KEV_MARKERS = ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")
KEV_CONTROL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def render_state(state: Any) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def option_label(option: Option) -> str:
    if option.text is None:
        return option.id
    if option.text.lower() == option.id.replace("_", " ").lower():
        return option.text
    return f"{option.id}: {option.text}"


def choices_of(record: Record) -> list[Option]:
    """The ordered targets of a record: options (+ null), levels, or candidates."""
    q = record.question
    # Record 校验保证三个来源互斥。Record validation makes these sources exclusive.
    choices = q.options or q.levels or record.candidates or ()
    return [*choices, NULL_OPTION] if q.allow_null else list(choices)


def _order(size: int, order: Iterable[int] | None):
    if order is None:
        return range(size)
    indices = list(order)
    if sorted(indices) != list(range(size)):
        raise ValueError("order must be a permutation of the candidates")
    return indices


# --------------------------------------------------------------------------- codebook


def code_candidates() -> list[str]:
    upper = string.ascii_uppercase
    return list(upper) + [a + b for a, b in product(upper, repeat=2)]


def single_token_id(tokenizer, text: str) -> int | None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) == 1 and ids[0] != tokenizer.unk_token_id and tokenizer.decode(ids).strip() == text:
        return ids[0]
    return None


def build_codebook(tokenizer, k: int) -> list[tuple[str, int]]:
    """The first ``k`` option codes that are single tokens for this tokenizer."""
    codes: dict[int, str] = {}
    for code in code_candidates():
        tid = single_token_id(tokenizer, code)
        if tid is not None:
            codes.setdefault(tid, code)
            if len(codes) == k:
                return [(label, token) for token, label in codes.items()]
    raise ValueError(f"the tokenizer has only {len(codes)} single-token option codes, need {k}")


def _required_code(tokenizer, word: str, label: str) -> tuple[str, int]:
    tid = single_token_id(tokenizer, word)
    if tid is None:
        raise ValueError(f"{label} is not a single token for this tokenizer")
    return word, tid


def level_codes(tokenizer, k: int) -> list[tuple[str, int]]:
    return [_required_code(tokenizer, str(i), f"level code {i}") for i in range(k)]


def yes_no_codes(tokenizer) -> list[tuple[str, int]]:
    """[(yes, id), (no, id)]; the noul logit is z_yes - z_no."""
    return [_required_code(tokenizer, word, repr(word)) for word in (YES, NO)]


# --------------------------------------------------------------------------- encoding


@dataclass
class Encoded:
    """One record as token ids plus what the readout needs."""

    input_ids: list[int]
    kind: str
    codes: list[int] = field(default_factory=list)  # ①: token ids to read, one per target
    positions: list[int] = field(default_factory=list)  # ③ list: last-token index per target
    pairs: list[list[int]] = field(default_factory=list)  # ③ pairs: one sequence per target


class PromptBuilder:
    def __init__(self, tokenizer, max_length: int, prompt: PromptConfig | None = None) -> None:
        self.tok = tokenizer
        # 缓存随分词器实例释放，不缓存请求正文。Cache codes and static options, never states.
        self._codes = lru_cache(32)(lambda build, *args: build(tokenizer, *args))
        self._ids = partial(tokenizer.encode, add_special_tokens=False)
        self._static = lru_cache(256)(self._ids)
        self.max_length = max_length
        self.prompt = prompt or PromptConfig()
        self.kev_markers: tuple[int, ...] = ()
        if self.prompt.style == "kev":
            markers = tuple(single_token_id(tokenizer, marker) for marker in KEV_MARKERS)
            if None in markers or len(set(markers)) != len(KEV_MARKERS):
                raise ValueError("the Kev prompt requires five distinct Qwen marker tokens")
            self.kev_markers = tuple(t for t in markers if t is not None)

    def _prefix(self, record: Record):
        """Prefix (state truncated to fit) followed by the tail segments."""
        context = record.input.context or {}
        head = self._static("Input:\n") if "state" in context else []
        state = self._ids(render_state(context["state"])) if "state" in context else []
        question = self._ids(f"\n\nQuestion: {record.input.query}")
        if criteria := record.question.criteria:
            notes = "".join(
                f"\nAnswer {word} if: {criteria[key]}"
                for key, word in (("true", YES), ("false", NO))
                if criteria.get(key)
            )
            if notes:
                question += self._ids(notes)
        return head, state, question

    def _assemble(self, record: Record, tail: list[list[int]], prefix=None) -> list[int]:
        head, state, question = prefix or self._prefix(record)
        fixed = len(head) + len(question) + sum(map(len, tail))
        budget = self.max_length - fixed
        if budget < 0:
            raise ValueError(f"{record.id}: question and options need {fixed} tokens > max_length")
        ids = [*head, *state[:budget], *question]
        for segment in tail:
            ids.extend(segment)
        return ids

    def answer_token(self, record: Record) -> Encoded:
        q = record.question
        if q.type == "multi_label":
            raise ValueError("the answer-token readout does not support multi_label")
        if self.prompt.style == "chat_json":
            return self.chat_json(record)
        if q.type == "noul":
            codes = self._codes(yes_no_codes)
            tail = [self._static("\n\nAnswer yes or no.\nAnswer:\n")]
        else:
            choices = choices_of(record)
            score = q.type == "score"
            codes = self._codes(level_codes if score else build_codebook, len(choices))
            header = "\n\nLevels:" if score else "\n\nOptions:"
            answer = "number of one level" if score else "code of one option"
            lines = "".join(
                f"\n{c}: {option_label(o)}" for (c, _), o in zip(codes, choices, strict=True)
            )
            tail = [
                self._static(header + lines),
                self._static(f"\n\nAnswer with the {answer}.\nAnswer:\n"),
            ]
        return Encoded(self._assemble(record, tail), q.type, codes=[t for _, t in codes])

    def chat_json(self, record: Record) -> Encoded:
        """The chat_json layout; the whole prompt is rendered once, so it is never truncated."""
        q = record.question
        if q.type not in ("choice", "score"):
            raise ValueError(f"{record.id}: the chat_json prompt takes choice and score questions")
        choices = choices_of(record)
        codes = self._codes(build_codebook, len(choices))
        context = record.input.context or {}
        payload: dict[str, Any] = {"state": context["state"]} if "state" in context else {}
        payload["question"] = record.input.query
        payload["options"] = [
            {"label": code, "key": o.id, "description": o.text}
            for (code, _), o in zip(codes, choices, strict=True)
        ]
        messages = [{"role": "system", "content": self.prompt.system}] if self.prompt.system else []
        messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self._ids(text)
        if len(ids) > self.max_length:
            raise ValueError(f"{record.id}: the prompt needs {len(ids)} tokens > max_length")
        return Encoded(ids, q.type, codes=[t for _, t in codes])

    def candidate_list(self, record: Record, order: Iterable[int] | None = None) -> Encoded:
        """List layout; ``order`` permutes candidates in the prompt, positions stay aligned
        with the record's targets."""
        q = record.question
        if q.type == "noul":
            ids = self._assemble(record, [self._static("\nAnswer:")])
            return Encoded(ids, q.type, positions=[len(ids) - 1])
        choices = choices_of(record)
        order = _order(len(choices), order)
        segments = [self._static(f"\n- {option_label(choices[j])}") for j in order]
        ids = self._assemble(record, [self._static("\n\nCandidates:")] + segments)
        end = len(ids)
        positions = [0] * len(choices)
        for j, seg in zip(reversed(order), reversed(segments), strict=True):
            positions[j] = end - 1
            end -= len(seg)
        return Encoded(ids, q.type, positions=positions)

    def candidate_pairs(self, record: Record) -> Encoded:
        if self.prompt.style == "jevforge":
            return self.jevforge(record)
        q = record.question
        if q.type == "noul":
            return Encoded([], q.type, pairs=[self.candidate_list(record).input_ids])
        prefix = self._prefix(record)
        header = self._static("\n\nCandidate:")
        pairs = [
            self._assemble(record, [header, self._static(f"\n- {option_label(o)}")], prefix)
            for o in choices_of(record)
        ]
        return Encoded([], q.type, pairs=pairs)

    def jevforge(self, record: Record) -> Encoded:
        if record.question.type != "choice":
            raise ValueError(f"{record.id}: the JevForge prompt accepts choice questions")
        state = render_state((record.input.context or {}).get("state", ""))
        prefix = self._ids(
            f"<|oj:state|>\n{state}\n<|oj:question|>\nchoice: {record.input.query}\n"
        )
        pairs = [
            prefix + self._static(f"[{option.id}] {option.text or ''}\n<|oj:answer|>")
            for option in choices_of(record)
        ]
        longest = max(map(len, pairs))
        if longest > self.max_length:
            raise ValueError(f"{record.id}: longest candidate needs {longest} tokens > max_length")
        return Encoded([], "choice", pairs=pairs)

    def kev(self, record: Record, order: Iterable[int] | None = None) -> Encoded:
        if record.question.type != "choice":
            raise ValueError(f"{record.id}: the Kev prompt accepts choice questions")
        state = (record.input.context or {}).get("state", "")
        if not isinstance(state, str):
            raise ValueError(f"{record.id}: the Kev prompt requires a text state")
        state_id, question_id, open_id, close_id, decide_id = self.kev_markers

        def user_ids(text: str, encode=self._ids) -> list[int]:
            # 字面标记属于文本，不可变成分隔符。Keep literal markers as text.
            return encode(KEV_CONTROL.sub(r"<¦\1¦>", text))

        ids = [state_id, *user_ids(state), question_id, *user_ids(record.input.query)]
        options = choices_of(record)
        positions = [0] * len(options)
        for index in _order(len(options), order):
            option = options[index]
            label = f"{option.id}: {option.text}" if option.text else option.id
            ids.extend([open_id, *user_ids(label, self._static), close_id])
            positions[index] = len(ids) - 1
        ids.append(decide_id)
        if len(ids) > self.max_length:
            raise ValueError(f"{record.id}: the Kev prompt needs {len(ids)} tokens > max_length")
        return Encoded(ids, "choice", positions=positions)
