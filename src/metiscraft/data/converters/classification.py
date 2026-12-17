"""分类数据转换器，共用硬标签与来源处理。Classification with shared hard-label provenance."""

from __future__ import annotations

import json
from functools import partial

from metiscraft.data.contract import Input, Option, Question, Record, Supervision, content_hash
from metiscraft.data.converters import Converter, ConverterContext, common
from metiscraft.data.converters import register as register
from metiscraft.data.store import _lines


class _Classification(Converter):
    def encoder(self, ctx: ConverterContext, split: str, question: Question, candidates=None):
        """同一划分共用题目、任务与元信息。Bind common fields once per split."""
        name = ctx.entry.name
        make_record = partial(Record, task_id=name, question=question, candidates=candidates)

        def encode(i, state, label, *, query=None, digest=None, key=None):
            query = ctx.entry.params["instructions"] if query is None else query
            rid = f"{name}:{split}:{i if key is None else key}"
            source = Input(query=query, context={"state": state})
            sup = Supervision(has_hard_label=True, kind=question.type, labels=label)
            origin = common.provenance(ctx, self, split, i, digest or content_hash(state))
            return make_record(id=rid, input=source, supervision=sup, provenance=origin)

        return encode


class BoolQ(_Classification, builtin="boolq"):
    """根据段落判断是非。Yes/no question about a passage."""

    def iter_records(self, ctx: ConverterContext, split: str):
        encode = self.encoder(ctx, split, Question(type="noul"))
        for i, row in enumerate(common.parquet_rows(ctx, split)):
            query, state = row["question"].strip(), row["passage"]
            query = query[:1].upper() + query[1:] + ("" if query.endswith("?") else "?")
            digest = content_hash(query, state)
            yield encode(i, state, bool(row["answer"]), query=query, digest=digest)


class TextChoice(_Classification, builtin="text_choice"):
    """Banking77、CLINC150 等单选任务。Keep the class order and explicit null labels."""

    pair = False

    def iter_records(self, ctx: ConverterContext, split: str):
        p = ctx.entry.params
        names = common.split_labels(ctx, p["label_field"])
        texts = p.get("option_texts", {}) if self.pair else {}
        null = None if self.pair else p.get("null_label")
        if null is not None and null not in names:
            raise ValueError(f"{ctx.entry.name}: null_label {null!r} is not a class")
        options = [Option(id=n, text=texts.get(n, common.humanize(n))) for n in names if n != null]
        question = Question(type="choice", options=options, allow_null=null is not None)
        encode = self.encoder(ctx, split, question)
        for i, row in enumerate(common.parquet_rows(ctx, split)):
            label = row[p["label_field"]]
            if not self.pair:
                state, name = row[p["text_field"]], names[label]
                yield encode(i, state, None if name == null else name)
            elif label is None or label < 0:
                ctx.stats[f"{split}:unlabelled"] += 1
            else:
                a, b = p["first_field"], p["second_field"]
                state = f"{a.capitalize()}: {row[a]}\n{b.capitalize()}: {row[b]}"
                yield encode(i, state, names[label], digest=content_hash(row[a], row[b]))


class PairChoice(TextChoice, builtin="pair_choice"):
    """成对句子分类。Sentence-pair classification for MNLI."""

    pair = True


class SST5(_Classification, builtin="sst5"):
    """将情感标注映射为五级分数。Map sentiment to five ordered levels."""

    def iter_records(self, ctx: ConverterContext, split: str):
        levels = common.numbered_options(ctx.entry.params["levels"])
        encode = self.encoder(ctx, split, Question(type="score", levels=levels))
        path = ctx.raw_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{ctx.entry.name}: missing {path.name}")
        for i, line in _lines(path, ctx.max_rows, skip_blank=False):
            row = json.loads(line)
            yield encode(i - 1, row["text"], int(row["label"]))


class TextMultiLabel(_Classification, builtin="text_multilabel"):
    """根据候选标签做多标签判断。Multi-label classification over a fixed vocabulary."""

    def iter_records(self, ctx: ConverterContext, split: str):
        p = ctx.entry.params
        names = common.split_labels(ctx, p["labels_field"])
        candidates = [Option(id=n, text=common.humanize(n)) for n in names]
        encode = self.encoder(ctx, split, Question(type="multi_label"), candidates)
        for i, row in enumerate(common.parquet_rows(ctx, split)):
            labels = sorted({names[j] for j in row[p["labels_field"]]})
            key = row.get(p.get("id_field", ""), i)
            yield encode(i, row[p["text_field"]], labels, key=str(key))
