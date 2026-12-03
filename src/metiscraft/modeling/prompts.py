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
from dataclasses import dataclass, field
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
    if q.type == "choice":
        return list(q.options or []) + ([NULL_OPTION] if q.allow_null else [])
    if q.type == "score":
        return list(q.levels or [])
    if q.type == "multi_label":
        return list(record.candidates or [])
    return []


# --------------------------------------------------------------------------- codebook


def code_candidates() -> list[str]:
    upper = list(string.ascii_uppercase)
    return upper + ["".join(p) for p in product(upper, repeat=2)]


def single_token_id(tokenizer, text: str) -> int | None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
        return None
    if tokenizer.decode(ids).strip() != text:
        return None
    return ids[0]


def build_codebook(tokenizer, k: int) -> list[tuple[str, int]]:
    """The first ``k`` option codes that are single tokens for this tokenizer."""
    codes: list[tuple[str, int]] = []
    seen: set[int] = set()
    for code in code_candidates():
        tid = single_token_id(tokenizer, code)
        if tid is not None and tid not in seen:
            codes.append((code, tid))
            seen.add(tid)
            if len(codes) == k:
                return codes
    raise ValueError(f"the tokenizer has only {len(codes)} single-token option codes, need {k}")


def level_codes(tokenizer, k: int) -> list[tuple[str, int]]:
    codes = []
    for i in range(k):
        tid = single_token_id(tokenizer, str(i))
        if tid is None:
            raise ValueError(f"level code {i} is not a single token for this tokenizer")
        codes.append((str(i), tid))
    return codes


def yes_no_codes(tokenizer) -> list[tuple[str, int]]:
    """[(yes, id), (no, id)]; the noul logit is z_yes - z_no."""
    out = []
    for word in (YES, NO):
        tid = single_token_id(tokenizer, word)
        if tid is None:
            raise ValueError(f"{word!r} is not a single token for this tokenizer")
        out.append((word, tid))
    return out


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
        self.max_length = max_length
        self.prompt = prompt or PromptConfig()
        self.kev_markers: tuple[int, ...] = ()
        if self.prompt.style == "kev":
            markers = tuple(single_token_id(tokenizer, marker) for marker in KEV_MARKERS)
            if None in markers or len(set(markers)) != len(KEV_MARKERS):
                raise ValueError("the Kev prompt requires five distinct Qwen marker tokens")
            self.kev_markers = tuple(t for t in markers if t is not None)

    def _ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def _assemble(self, record: Record, tail: list[list[int]]) -> list[int]:
        """Prefix (state truncated to fit) followed by the tail segments."""
        context = record.input.context or {}
        head = self._ids("Input:\n") if "state" in context else []
        state = self._ids(render_state(context["state"])) if "state" in context else []
        question = self._ids(f"\n\nQuestion: {record.input.query}")
        criteria = record.question.criteria or {}
        notes = []
        if criteria.get("true"):
            notes.append(f"Answer yes if: {criteria['true']}")
        if criteria.get("false"):
            notes.append(f"Answer no if: {criteria['false']}")
        question += self._ids("".join("\n" + n for n in notes))
        fixed = len(head) + len(question) + sum(len(t) for t in tail)
        budget = self.max_length - fixed
        if budget < 0:
            raise ValueError(f"{record.id}: question and options need {fixed} tokens > max_length")
        return head + state[:budget] + question + [i for seg in tail for i in seg]

    def answer_token(self, record: Record) -> Encoded:
        q = record.question
        if q.type == "multi_label":
            raise ValueError("the answer-token readout does not support multi_label")
        if self.prompt.style == "chat_json":
            return self.chat_json(record)
        if q.type == "noul":
            codes = yes_no_codes(self.tok)
            tail = [self._ids("\n\nAnswer yes or no.\nAnswer:\n")]
            return Encoded(self._assemble(record, tail), q.type, codes=[t for _, t in codes])
        choices = choices_of(record)
        if q.type == "score":
            codes = level_codes(self.tok, len(choices))
            header = "\n\nLevels:"
            instruction = "\n\nAnswer with the number of one level.\nAnswer:\n"
        else:
            codes = build_codebook(self.tok, len(choices))
            header = "\n\nOptions:"
            instruction = "\n\nAnswer with the code of one option.\nAnswer:\n"
        lines = "".join(
            f"\n{code}: {option_label(o)}" for (code, _), o in zip(codes, choices, strict=True)
        )
        tail = [self._ids(header + lines), self._ids(instruction)]
        return Encoded(self._assemble(record, tail), q.type, codes=[t for _, t in codes])

    def chat_json(self, record: Record) -> Encoded:
        """The chat_json layout; the whole prompt is rendered once, so it is never truncated."""
        q = record.question
        if q.type not in ("choice", "score"):
            raise ValueError(f"{record.id}: the chat_json prompt takes choice and score questions")
        choices = choices_of(record)
        codes = build_codebook(self.tok, len(choices))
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

    def candidate_list(self, record: Record, order: list[int] | None = None) -> Encoded:
        """List layout; ``order`` permutes candidates in the prompt, positions stay aligned
        with the record's targets."""
        q = record.question
        if q.type == "noul":
            ids = self._assemble(record, [self._ids("\nAnswer:")])
            return Encoded(ids, q.type, positions=[len(ids) - 1])
        choices = choices_of(record)
        order = list(range(len(choices))) if order is None else list(order)
        if sorted(order) != list(range(len(choices))):
            raise ValueError("order must be a permutation of the candidates")
        segments = [self._ids(f"\n- {option_label(choices[j])}") for j in order]
        ids = self._assemble(record, [self._ids("\n\nCandidates:")] + segments)
        ends = []
        end = len(ids)
        for seg in reversed(segments):
            ends.append(end - 1)
            end -= len(seg)
        ends.reverse()
        positions = [0] * len(choices)
        for slot, j in enumerate(order):
            positions[j] = ends[slot]
        return Encoded(ids, q.type, positions=positions)

    def candidate_pairs(self, record: Record) -> Encoded:
        if self.prompt.style == "jevforge":
            return self.jevforge(record)
        q = record.question
        if q.type == "noul":
            return Encoded([], q.type, pairs=[self._assemble(record, [self._ids("\nAnswer:")])])
        pairs = [
            self._assemble(
                record, [self._ids("\n\nCandidate:"), self._ids(f"\n- {option_label(o)}")]
            )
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
            prefix + self._ids(f"[{option.id}] {option.text or ''}\n<|oj:answer|>")
            for option in choices_of(record)
        ]
        longest = max(map(len, pairs))
        if longest > self.max_length:
            raise ValueError(f"{record.id}: longest candidate needs {longest} tokens > max_length")
        return Encoded([], "choice", pairs=pairs)

    def kev(self, record: Record, order: list[int] | None = None) -> Encoded:
        if record.question.type != "choice":
            raise ValueError(f"{record.id}: the Kev prompt accepts choice questions")
        state = (record.input.context or {}).get("state", "")
        if not isinstance(state, str):
            raise ValueError(f"{record.id}: the Kev prompt requires a text state")
        state_id, question_id, open_id, close_id, decide_id = self.kev_markers

        def user_ids(text: str) -> list[int]:
            # 字面标记属于文本，不可变成分隔符。Keep literal markers as text.
            return self._ids(KEV_CONTROL.sub(r"<¦\1¦>", text))

        ids = [state_id, *user_ids(state), question_id, *user_ids(record.input.query)]
        options = choices_of(record)
        positions = [0] * len(options)
        for index in range(len(options)) if order is None else order:
            option = options[index]
            label = f"{option.id}: {option.text}" if option.text else option.id
            ids.extend([open_id, *user_ids(label), close_id])
            positions[index] = len(ids) - 1
        ids.append(decide_id)
        if len(ids) > self.max_length:
            raise ValueError(f"{record.id}: the Kev prompt needs {len(ids)} tokens > max_length")
        return Encoded(ids, "choice", positions=positions)
