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
from typing import Any

from metiscraft.config import PromptConfig, _require
from metiscraft.data.contract import NULL_OPTION_ID, Option, Record, _options

NULL_OPTION = Option(id=NULL_OPTION_ID, text="None of the above")
YES, NO = "yes", "no"
KEV_MARKERS = ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")
KEV_CONTROL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def render_state(state: Any) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def option_label(option: Option) -> str:
    key, text = option.id, option.text
    if text is None:
        return key
    return text if text.lower() == key.replace("_", " ").lower() else f"{key}: {text}"


def choices_of(record: Record) -> list[Option]:
    """The ordered targets of a record: options (+ null), levels, or candidates."""
    choices = _options(record)
    return [*choices, NULL_OPTION] if record.question.allow_null else list(choices)


def _append_options(ids: list[int], rec: Record, order: Iterable[int] | None, encode) -> list[int]:
    """按展示顺序编码，按原标签顺序返回末尾位置。Map displayed ends back to target order."""
    options = choices_of(rec)
    indices = range(len(options)) if order is None else list(order)
    if order is not None and sorted(indices) != list(range(len(options))):
        raise ValueError("order must be a permutation of the candidates")
    positions = [0] * len(options)
    for index in indices:
        ids.extend(encode(options[index]))
        positions[index] = len(ids) - 1
    return positions


# --------------------------------------------------------------------------- codebook


def code_candidates() -> list[str]:
    upper = string.ascii_uppercase
    return [prefix + letter for prefix in ("", *upper) for letter in upper]


def single_token_id(tokenizer, text: str) -> int | None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    single = len(ids) == 1 and ids[0] != tokenizer.unk_token_id
    return ids[0] if single and tokenizer.decode(ids).strip() == text else None


def build_codebook(tokenizer, k: int) -> list[tuple[str, int]]:
    """The first ``k`` option codes that are single tokens for this tokenizer."""
    codes: dict[int, str] = {}
    for code in code_candidates():
        if (tid := single_token_id(tokenizer, code)) is not None:
            codes.setdefault(tid, code)
            if len(codes) == k:
                return [(label, token) for token, label in codes.items()]
    raise ValueError(f"the tokenizer has only {len(codes)} single-token option codes, need {k}")


def _required_code(tokenizer, word: str, label: str) -> tuple[str, int]:
    tid = single_token_id(tokenizer, word)
    _require(tid is not None, f"{label} is not a single token for this tokenizer")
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
        self.max_length, self.prompt = max_length, prompt or PromptConfig()
        self.kev_markers: tuple[int, ...] = ()
        if self.prompt.style == "kev":
            markers = (single_token_id(tokenizer, m) for m in KEV_MARKERS)
            self.kev_markers = tuple(m for m in markers if m is not None)
            if len(set(self.kev_markers)) != len(KEV_MARKERS):
                raise ValueError("the Kev prompt requires five distinct Qwen marker tokens")

    def _prefix(self, record: Record):
        """分段编码，候选对复用同一前缀。Encode once for all candidate pairs."""
        context = record.input.context or {}
        head = self._static("Input:\n") if "state" in context else []
        state = self._ids(render_state(context["state"])) if "state" in context else []
        question = self._ids(f"\n\nQuestion: {record.input.query}")
        if criteria := record.question.criteria:
            words = ((YES, criteria.get("true")), (NO, criteria.get("false")))
            if notes := "".join(f"\nAnswer {word} if: {text}" for word, text in words if text):
                question += self._ids(notes)

        def with_tail(tail):
            fixed = len(head) + len(question) + len(tail)
            self._check_length(record, fixed, "question and options need")
            return [*head, *state[: self.max_length - fixed], *question, *tail]

        return with_tail

    def _check_length(self, record: Record, length: int, label: str) -> None:
        if length > self.max_length:
            raise ValueError(f"{record.id}: {label} {length} tokens > max_length")

    def _labeled(self, record: Record, codebook):
        """两个模板共用标签和读出 ID。Share labels and output token IDs across templates."""
        choices = choices_of(record)
        labels, tokens = zip(*self._codes(codebook, len(choices)), strict=True)
        return zip(labels, choices, strict=True), list(tokens)

    def answer_token(self, record: Record) -> Encoded:
        kind = record.question.type
        _require(kind != "multi_label", "the answer-token readout does not support multi_label")
        if self.prompt.style == "chat_json":
            return self.chat_json(record)
        if kind == "noul":
            codes = [token for _, token in self._codes(yes_no_codes)]
            tail = self._static("\n\nAnswer yes or no.\nAnswer:\n")
        else:
            score = kind == "score"
            options, codes = self._labeled(record, level_codes if score else build_codebook)
            header = "\n\nLevels:" if score else "\n\nOptions:"
            answer = "number of one level" if score else "code of one option"
            lines = "".join(f"\n{code}: {option_label(o)}" for code, o in options)
            suffix = f"\n\nAnswer with the {answer}.\nAnswer:\n"
            tail = self._static(header + lines) + self._static(suffix)
        return Encoded(self._prefix(record)(tail), kind, codes=codes)

    def chat_json(self, record: Record) -> Encoded:
        """The chat_json layout; the whole prompt is rendered once, so it is never truncated."""
        if record.question.type not in ("choice", "score"):
            raise ValueError(f"{record.id}: the chat_json prompt takes choice and score questions")
        options, codes = self._labeled(record, build_codebook)
        context = record.input.context or {}
        payload: dict[str, Any] = {"state": context["state"]} if "state" in context else {}
        payload["question"] = record.input.query
        payload["options"] = [dict(label=c, key=o.id, description=o.text) for c, o in options]
        messages = [{"role": "system", "content": self.prompt.system}] if self.prompt.system else []
        messages.append({"role": "user", "content": render_state(payload)})
        chat = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self._ids(self.tok.apply_chat_template(messages, **chat))
        self._check_length(record, len(ids), "the prompt needs")
        return Encoded(ids, record.question.type, codes=codes)

    def candidate_list(self, record: Record, order: Iterable[int] | None = None) -> Encoded:
        """List layout; ``order`` permutes candidates in the prompt, positions stay aligned
        with the record's targets."""
        # 二分类的读出点是回答标记末尾。For binary questions read the answer marker itself.
        binary = record.question.type == "noul"
        tail = list(self._static("\nAnswer:" if binary else "\n\nCandidates:"))
        ends = [len(tail) - 1] if binary else _append_options(tail, record, order, self._candidate)
        ids = self._prefix(record)(tail)
        offset = len(ids) - len(tail)
        return Encoded(ids, record.question.type, positions=[offset + p for p in ends])

    def _candidate(self, option: Option) -> list[int]:
        return self._static(f"\n- {option_label(option)}")

    def candidate_pairs(self, record: Record) -> Encoded:
        if self.prompt.style == "jevforge":
            return self.jevforge(record)
        if record.question.type == "noul":
            return Encoded([], "noul", pairs=[self.candidate_list(record).input_ids])
        complete, header = self._prefix(record), self._static("\n\nCandidate:")
        pairs = [complete(header + self._candidate(o)) for o in choices_of(record)]
        return Encoded([], record.question.type, pairs=pairs)

    def _choice_state(self, record: Record, style: str):
        if record.question.type != "choice":
            raise ValueError(f"{record.id}: the {style} prompt accepts choice questions")
        return (record.input.context or {}).get("state", "")

    def jevforge(self, record: Record) -> Encoded:
        state = render_state(self._choice_state(record, "JevForge"))
        query = record.input.query
        prefix = self._ids(f"<|oj:state|>\n{state}\n<|oj:question|>\nchoice: {query}\n")
        tails = (f"[{o.id}] {o.text or ''}\n<|oj:answer|>" for o in choices_of(record))
        pairs = [prefix + self._static(tail) for tail in tails]
        self._check_length(record, max(map(len, pairs)), "longest candidate needs")
        return Encoded([], "choice", pairs=pairs)

    def kev(self, record: Record, order: Iterable[int] | None = None) -> Encoded:
        state = self._choice_state(record, "Kev")
        _require(isinstance(state, str), f"{record.id}: the Kev prompt requires a text state")
        state_id, question_id, open_id, close_id, decide_id = self.kev_markers

        def user_ids(text: str, encode=self._ids) -> list[int]:
            # 字面标记属于文本，不可变成分隔符。Keep literal markers as text.
            return encode(KEV_CONTROL.sub(r"<¦\1¦>", text))

        def segment(option: Option) -> list[int]:
            label = f"{option.id}: {option.text}" if option.text else option.id
            return [open_id, *user_ids(label, self._static), close_id]

        ids = [state_id, *user_ids(state), question_id, *user_ids(record.input.query)]
        positions = _append_options(ids, record, order, segment)
        ids.append(decide_id)
        self._check_length(record, len(ids), "the Kev prompt needs")
        return Encoded(ids, "choice", positions=positions)
