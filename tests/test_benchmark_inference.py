"""仅用合成结果验证验收逻辑。Exercise the gate with synthetic outputs only."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.benchmark_inference import (
    ERROR_LIMITS,
    RAW_SCORE_ATOL,
    RECIPES,
    ROUNDS,
    VERSIONS,
    compare,
    prepare,
    save,
    summarize,
)


def trials():
    return [
        {
            "version": version,
            "readout": readout,
            "round": i,
            "seconds": 3 if version == "baseline" else 2,
            "changed_ids": [],
            "load_s": 3.0,
            "peak_allocated_bytes": 1024,
            "process_peak_rss_kib_linux": 512,
            "historical_training_samples_s": None,
            "asgi": None,
            **dict.fromkeys(ERROR_LIMITS, 0.0),
        }
        for readout in RECIPES
        for version in VERSIONS
        for i in range(ROUNDS)
    ]


class BenchmarkTests(unittest.TestCase):
    def test_median_and_test_only_gate(self):
        data = trials()
        self.assertEqual(len(data), 20)
        data[0]["seconds"] = 1000
        result = summarize(data, "test", 3080)
        self.assertAlmostEqual(result["geometric_speedup"], 1.5)
        self.assertTrue(result["test_gate_passed"])
        self.assertFalse(summarize(data, "dev", 537)["test_gate_passed"])

    def test_fail_closed(self):
        data = trials()
        for bad in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                summarize([{**data[0], "seconds": bad}, *data[1:]], "test", 3080)
        with self.assertRaises(ValueError):
            summarize(data[1:], "test", 3080)
        for change in (
            {"changed_ids": ["id"]},
            {"max_abs_probability_error": 0.01},
            {"max_abs_uncertainty_error": 0.01},
            {"max_abs_raw_score_error": 2 * RAW_SCORE_ATOL},
            {"max_abs_raw_score_error": float("nan")},
        ):
            data[-1].update(change)
            self.assertFalse(summarize(data, "test", 3080)["test_gate_passed"])
            data = trials()
        # 一项极快也不能掩盖另一项退化。A fast path cannot conceal another regression.
        for trial in data:
            if trial["version"] == "candidate":
                trial["seconds"] = 0.1 if trial["readout"] == "answer" else 4
        self.assertFalse(summarize(data, "test", 3080)["test_gate_passed"])

    def test_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            source, ref, test = [Path(temp) / name for name in ("source", "ref", "test")]

            def write(path, row):
                path.write_text(json.dumps(row) + "\n")

            ids = ["a", "b"]
            record = {"id": "one", "task_id": "t"}
            write(source, {**record, "question": {"options": [{"id": x} for x in ids]}})
            output = {
                **record,
                "choice_ids": ids,
                "kind": "choice",
                "raw_scores": [2.1972245773362196, 0.0],
                "probabilities": [0.9, 0.1],
                "probability_semantics": "categorical over options; sums to 1",
                "calibration": {
                    "method": "temperature",
                    "temperature": 1.0,
                    "group": "t|choice",
                    "fallback_reason": None,
                },
                "base_verification": "verified",
                "decision": "a",
                "abstained": False,
                "uncertainty": 1.0 - 0.9,
            }
            write(ref, output)
            write(
                test, {**output, "probabilities": [0.2, 0.8], "decision": "b", "uncertainty": 0.2}
            )
            diff = compare(source, ref, test, 1)
            self.assertAlmostEqual(diff["max_abs_probability_error"], 0.7)
            self.assertAlmostEqual(diff["max_abs_uncertainty_error"], 0.1)
            self.assertEqual(diff["changed_ids"], ["one"])

            # 分数整体平移时概率和决策均不变。A common offset preserves probabilities and decisions.
            for shift, allowed in ((0.0, True), (RAW_SCORE_ATOL / 2, True), (1000.0, False)):
                write(test, {**output, "raw_scores": [x + shift for x in output["raw_scores"]]})
                diff = compare(source, ref, test, 1)
                self.assertEqual(diff["changed_ids"], [])
                self.assertEqual(diff["max_abs_probability_error"], 0)
                self.assertAlmostEqual(diff["max_abs_raw_score_error"], shift)
                data = trials()
                data[-1].update(diff)
                result = summarize(data, "test", 3080)
                self.assertEqual(result["equivalent"], allowed)
                self.assertEqual(result["test_gate_passed"], allowed)
                diagnostics = result["measurements"]["scalar"]["diagnostics"]["candidate"]
                self.assertEqual(
                    diagnostics["max_abs_raw_score_error"], diff["max_abs_raw_score_error"]
                )

            for bad in (
                {"id": "two"},
                {"task_id": "wrong"},
                {"choice_ids": ids[::-1]},
                {"raw_scores": [0]},
                {"raw_scores": [0, 1, 2]},
                {"raw_scores": [float("nan"), 0]},
                {"raw_scores": [0, float("inf")]},
                {"raw_scores": [False, 0]},
                {"probabilities": [float("nan"), 1]},
                {"probabilities": [0.1, 0.1]},
                {"probability_semantics": "wrong"},
                {"calibration": None},
                {"calibration": {**output["calibration"], "temperature": 2.0}},
                {"calibration": {**output["calibration"], "group": "*|choice"}},
                {"base_verification": "legacy_unverified"},
                {"decision": "b"},
                {"abstained": True},
                {"uncertainty": 0.0},
                {"uncertainty": float("nan")},
            ):
                write(test, {**output, **bad})
                with self.assertRaises(ValueError):
                    compare(source, ref, test, 1)
            for field in output:
                write(test, {k: v for k, v in output.items() if k != field})
                with self.subTest(missing=field), self.assertRaises(ValueError):
                    compare(source, ref, test, 1)
            write(test, output)
            write(ref, {**output, "raw_scores": [float("nan"), 0]})
            with self.assertRaises(ValueError):
                compare(source, ref, test, 1)
            write(ref, output)
            test.write_text("")
            with self.assertRaises(ValueError):
                compare(source, ref, test, 1)

    def test_altered_data_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = root / "baseline/recipes/banking77"
            recipe.mkdir(parents=True)
            split = {"sha256": "invalid", "file": "input"}
            dataset = {"version": "version", "splits": {"dev": split}}
            save(recipe / "baseline_results.json", {"dataset": dataset})
            data = root / "banking77/version"
            data.mkdir(parents=True)
            (data / "input").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                prepare(root, root, "dev")
