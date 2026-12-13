"""仅用临时评测文件测试。Compare synthetic run files without importing a model."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.compare_runs import compare_runs

TOOL = Path(__file__).resolve().parents[1] / "scripts" / "compare_runs.py"
DATA = {"name": "toy", "version": "v1", "manifests": {"data.json": "a" * 64}}
CHOICE = {
    "id": "a",
    "task_id": "demo",
    "kind": "choice",
    "choice_ids": ["x", "__null__"],
    "scores": [1.0, 0.0],
    "labels": None,
    "has_hard_label": None,
    "soft": [0.2, 0.8],
    "target": [0.2, 0.8],
}
NOUL = {
    "id": "b",
    "task_id": "demo",
    "kind": "noul",
    "choice_ids": [],
    "scores": [-1.0],
    "labels": False,
    "has_hard_label": True,
    "target": [0.0],
}
ROWS = [CHOICE, NOUL]


def metrics(nll=1.0):
    return {
        "choice": {
            "n": 1,
            "n_hard": 0,
            "n_soft": 1,
            "n_hard_unknown": 1,
            "accuracy": None,
            "nll_soft": nll,
            "undefined_reasons": {"accuracy": "no_known_hard_labels"},
        },
        "noul": {
            "n": 1,
            "n_hard": 1,
            "n_soft": 0,
            "n_hard_unknown": 0,
            "accuracy": 1.0,
            "auc": None,
            "undefined_reasons": {"auc": "hard_labels_have_only_one_class"},
        },
    }


def write_run(run, rows=ROWS, data=DATA, methods=None, split="dev"):
    ev = run / "eval"
    ev.mkdir(exist_ok=True, parents=True)
    (run / "data.json").write_text(json.dumps({**data, "root": str(run)}), encoding="utf-8")
    (ev / f"{split}.predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (ev / "metrics.json").write_text(
        json.dumps({split: methods or {"model": metrics()}}), encoding="utf-8"
    )


class CompareRunsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = Path(tmp.name) / "a", Path(tmp.name) / "b"
        write_run(self.a)

    def test_per_method_deltas_keep_unknowns_and_missing_methods(self):
        write_run(self.a, methods={"model": metrics(), "model + temperature": metrics(0.5)})
        write_run(
            self.b,
            rows=[{**CHOICE, "scores": [2, 3]}, NOUL],
            methods={
                "model": metrics(0.75),
                "model + temperature": metrics(0.625),
                "prior": metrics(),
            },
        )
        report = compare_runs(self.a, self.b)
        self.assertEqual(report["aligned_rows"], 2)
        self.assertEqual(report["counts"]["choice"]["n_hard_unknown"], 1)
        methods = report["methods"]
        self.assertEqual(methods["model"]["choice"]["delta"], {"nll_soft": -0.25, "accuracy": None})
        self.assertEqual(methods["model + temperature"]["choice"]["delta"]["nll_soft"], 0.125)
        self.assertIsNone(methods["prior"]["choice"]["baseline"])
        self.assertIsNone(methods["prior"]["choice"]["delta"]["nll_soft"])
        noul = methods["model"]["noul"]
        self.assertIsNone(noul["delta"]["auc"])
        self.assertEqual(
            noul["candidate"]["undefined_reasons"]["auc"], "hard_labels_have_only_one_class"
        )

    def test_dataset_mismatch(self):
        for key, bad in (
            ("name", "wrong"),
            ("version", "wrong"),
            ("manifests", {"data.json": "b" * 64}),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                write_run(self.b, data={**DATA, key: bad})
                compare_runs(self.a, self.b)

    def test_row_identity_order_and_supervision(self):
        changes = {
            "id": "z",
            "task_id": "other",
            "kind": "score",
            "choice_ids": ["__null__", "x"],
            "labels": "x",
            "target": [0, 1],
            "soft": [0, 1],
            "has_hard_label": True,
        }
        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                write_run(self.b, rows=[{**CHOICE, key: value}, NOUL])
                compare_runs(self.a, self.b)
        for rows in (ROWS[::-1], ROWS[:1], [CHOICE, {**NOUL, "labels": 0}]):
            with self.assertRaises(ValueError):
                write_run(self.b, rows)
                compare_runs(self.a, self.b)

    def test_rejects_invalid_or_stale_evidence_even_on_self_comparison(self):
        for bad in ([CHOICE, CHOICE], [{**CHOICE, "scores": [None, 1]}], []):
            with self.assertRaises(ValueError):
                write_run(self.b, rows=bad)
                compare_runs(self.b, self.b)
        for key, value in (
            ("n", 0),
            ("n_hard_unknown", 0),
            ("n_soft", 0),
            ("nll_soft", float("nan")),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                altered = metrics()
                altered["choice"][key] = value
                write_run(self.b, methods={"model": metrics(), "prior": altered})
                compare_runs(self.b, self.b)

    def test_cli_selects_one_split_and_fails_without_it(self):
        for split in ("test", "eval_only"):
            write_run(self.b, split=split)
            cmd = [sys.executable, str(TOOL), str(self.b), str(self.b)]
            success = subprocess.run([*cmd, "--split", split], capture_output=True, check=True)
            self.assertEqual(json.loads(success.stdout)["split"], split)
            missing = subprocess.run(cmd, capture_output=True)
            self.assertEqual(missing.returncode, 2)
            self.assertEqual(missing.stdout, b"")
            self.assertIn(b"dev", missing.stderr)
