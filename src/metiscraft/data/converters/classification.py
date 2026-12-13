"""分类数据转换器，共用硬标签与来源处理。Classification with shared hard-label provenance."""

from __future__ import annotations

import json
from itertools import islice

from metiscraft.data.contract import Input, Option, Question, Record, Supervision, content_hash
from metiscraft.data.converters import Converter, ConverterContext, register
from metiscraft.data.converters.common import humanize, parquet_rows, provenance, split_labels


class _Classification(Converter):
    version = "2"

    def encoder(self, ctx: ConverterContext, split: str, question: Question, candidates=None):
        """同一划分共用题目、任务与元信息。Bind common fields once per split."""
        name = ctx.entry.name

        def encode(i, state, label, *, query=None, digest=None, key=None):
            if query is None:
                query = ctx.entry.params["instructions"]
            record = Record(
                id=f"{name}:{split}:{i if key is None else key}",
                task_id=name,
                input=Input(query=query, context={"state": state}),
                question=question,
                candidates=candidates,
                supervision=Supervision(has_hard_label=True, kind=question.type, labels=label),
                provenance=provenance(ctx, self, split, i, digest or content_hash(state)),
            )
            return record.model_dump(mode="json", exclude_none=True)

        return encode


@register
class BoolQ(_Classification):
    """根据段落判断是非。Yes/no question about a passage."""

    name = "boolq"

    def iter_split(self, ctx: ConverterContext, split: str):
        encode = self.encoder(ctx, split, Question(type="noul"))
        for i, row in enumerate(parquet_rows(ctx, split)):
            query = row["question"].strip()
            query = query[:1].upper() + query[1:]
            if not query.endswith("?"):
                query += "?"
            state = row["passage"]
            digest = content_hash(query, state)
            yield encode(i, state, bool(row["answer"]), query=query, digest=digest)


@register
class TextChoice(_Classification):
    """Banking77、CLINC150 等单选任务。Keep the class order and explicit null labels."""

    name = "text_choice"
    pair = False

    def iter_split(self, ctx: ConverterContext, split: str):
        p = ctx.entry.params
        names = split_labels(ctx, p["label_field"])
        texts = p.get("option_texts", {}) if self.pair else {}
        null = None if self.pair else p.get("null_label")
        if null is not None and null not in names:
            raise ValueError(f"{ctx.entry.name}: null_label {null!r} is not a class")
        question = Question(
            type="choice",
            options=[Option(id=n, text=texts.get(n, humanize(n))) for n in names if n != null],
            allow_null=null is not None,
        )
        encode = self.encoder(ctx, split, question)
        for i, row in enumerate(parquet_rows(ctx, split)):
            label = row[p["label_field"]]
            if self.pair:
                if label is None or label < 0:
                    ctx.stats[f"{split}:unlabelled"] += 1
                    continue
                a, b = p["first_field"], p["second_field"]
                state = f"{a.capitalize()}: {row[a]}\n{b.capitalize()}: {row[b]}"
                digest = content_hash(row[a], row[b])
            else:
                state, digest = row[p["text_field"]], None
            name = names[label]
            yield encode(i, state, None if name == null else name, digest=digest)


@register
class PairChoice(TextChoice):
    """成对句子分类。Sentence-pair classification for MNLI."""

    name = "pair_choice"
    pair = True


@register
class SST5(_Classification):
    """将情感标注映射为五级分数。Map sentiment to five ordered levels."""

    name = "sst5"

    def iter_split(self, ctx: ConverterContext, split: str):
        levels = [Option(id=str(i), text=t) for i, t in enumerate(ctx.entry.params["levels"])]
        encode = self.encoder(ctx, split, Question(type="score", levels=levels))
        path = ctx.raw_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{ctx.entry.name}: missing {path.name}")
        with path.open(encoding="utf-8") as fh:
            for i, line in enumerate(islice(fh, ctx.max_rows)):
                row = json.loads(line)
                yield encode(i, row["text"], int(row["label"]))


@register
class TextMultiLabel(_Classification):
    """根据候选标签做多标签判断。Multi-label classification over a fixed vocabulary."""

    name = "text_multilabel"

    def iter_split(self, ctx: ConverterContext, split: str):
        p = ctx.entry.params
        names = split_labels(ctx, p["labels_field"])
        candidates = [Option(id=n, text=humanize(n)) for n in names]
        encode = self.encoder(ctx, split, Question(type="multi_label"), candidates)
        for i, row in enumerate(parquet_rows(ctx, split)):
            labels = sorted({names[j] for j in row[p["labels_field"]]})
            key = row.get(p.get("id_field", ""), i)
            yield encode(i, row[p["text_field"]], labels, key=str(key))
