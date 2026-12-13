r"""在同一张 GPU 上交替测量 Banking77 批量推理。Compare local sealed Banking77 runs.

python scripts/benchmark_inference.py --device 0 --split dev --output NEW_DIR \
    --data-root DATA --base-path QWEN --answer-artifact RUN_A/artifact \
    --scalar-artifact RUN_B/artifact [--http]

使用已训练的主线配方、同级 calibration 和固定数据。只读本地模型，不下载或训练。
Use the pinned recipes, sibling calibration directories and the sealed local 0.6B base.
Use dev for tuning. Only test can satisfy the throughput gate. Reserve a single idle
GPU and enough disk for twenty prediction files. Optional HTTP uses FastAPI TestClient.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "3858671ca2253bd7866d405c7b3425690c66ce5d"
WEIGHTS = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
RECIPES = {"answer": "answer-token", "scalar": "candidate-scalar"}
VERSIONS = ("baseline", "candidate")
ROUNDS = 5
TOLERANCE = 1e-5
# 同时平移所有分数不会改变 softmax 概率，原始分数需独立验收。
# A constant logit shift preserves softmax, so check raw scores independently.
RAW_SCORE_ATOL = 1e-5
ERROR_LIMITS = {
    "max_abs_probability_error": TOLERANCE,
    "max_abs_raw_score_error": RAW_SCORE_ATOL,
    "max_abs_uncertainty_error": TOLERANCE,
}


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n", "utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def snapshot(tmp):
    # 两份源码都隔离，避免工作区变化或已安装包影响结果。
    # Freeze both sources so edits and installed packages cannot change a trial.
    archive = git("archive", "--format=zip", BASELINE, "src", "recipes/banking77")
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        files.extractall(tmp / "baseline")
    code = tmp / "candidate/src"
    shutil.copytree(ROOT / "src", code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "files": {str(p.relative_to(code)): sha(p) for p in sorted(code.rglob("*")) if p.is_file()},
    }


def prepare(tmp, data_root, split):
    # 先核对冻结的划分，再移除监督信息，保持原记录顺序。
    # Verify the pinned bytes, then remove supervision without reordering records.
    info = json.loads((tmp / "baseline/recipes/banking77/baseline_results.json").read_text())
    dataset = info["dataset"]
    spec = dataset["splits"][split]
    source = data_root / "banking77" / dataset["version"] / spec["file"]
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"unrecognized Banking77 {split} split: {source}")
    with (
        (tmp / "input.jsonl").open("w", encoding="utf-8") as data,
        (tmp / "warmup.jsonl").open("w", encoding="utf-8") as warm,
    ):
        for i, line in enumerate(raw.splitlines()):
            item = json.loads(line)
            item.pop("supervision")
            encoded = json.dumps(item, ensure_ascii=False) + "\n"
            data.write(encoded)
            if i < 64:
                warm.write(encoded)
    return {**spec, "version": dataset["version"], "input_sha256": sha(tmp / "input.jsonl")}


def finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_prediction(record, ids, row):
    # 固定的 Banking77 配方均使用已验证的基座和温度校准。
    # Both pinned Banking77 recipes require verified weights and temperature calibration.
    key = record["id"]
    if (
        not isinstance(row, dict)
        or row.get("id") != key
        or row.get("task_id") != record["task_id"]
        or row.get("kind") != "choice"
        or row.get("choice_ids") != ids
        or row.get("base_verification") != "verified"
        or row.get("abstained") is not False
        or row.get("probability_semantics") != "categorical over options; sums to 1"
    ):
        raise ValueError(f"invalid or misaligned prediction for {key}")
    calibration = row.get("calibration")
    if (
        not isinstance(calibration, dict)
        or calibration.get("method") != "temperature"
        or not {"group", "fallback_reason"} <= calibration.keys()
        or not finite_number(calibration.get("temperature"))
        or calibration["temperature"] <= 0
    ):
        raise ValueError(f"invalid calibration for {key}")
    for name in ("probabilities", "raw_scores"):
        values = row.get(name)
        if (
            not isinstance(values, list)
            or len(values) != len(ids)
            or not all(map(finite_number, values))
        ):
            raise ValueError(f"invalid {name} for {key}")
    probs = row["probabilities"]
    uncertainty = row.get("uncertainty")
    if (
        not all(0 <= p <= 1 for p in probs)
        or abs(sum(probs) - 1) > TOLERANCE
        or row.get("decision") != ids[probs.index(max(probs))]
        or not finite_number(uncertainty)
        or not 0 <= uncertainty <= 1
        or abs(uncertainty - (1 - max(probs))) > TOLERANCE
    ):
        raise ValueError(f"inconsistent probabilities, decision or uncertainty for {key}")


def compare(source, reference, result, expected):
    mismatches = []
    errors = dict.fromkeys(ERROR_LIMITS, 0.0)
    count = 0
    for record, old, new in zip(rows(source), rows(reference), rows(result), strict=True):
        ids = [option["id"] for option in record["question"]["options"]]
        for row in (old, new):
            validate_prediction(record, ids, row)
        if old["calibration"] != new["calibration"]:
            raise ValueError(f"calibration changed for {record['id']}")
        if old["decision"] != new["decision"]:
            mismatches.append(record["id"])
        for field, key in (
            ("probabilities", "max_abs_probability_error"),
            ("raw_scores", "max_abs_raw_score_error"),
        ):
            delta = max(abs(a - b) for a, b in zip(old[field], new[field], strict=True))
            errors[key] = max(errors[key], delta)
        errors["max_abs_uncertainty_error"] = max(
            errors["max_abs_uncertainty_error"], abs(old["uncertainty"] - new["uncertainty"])
        )
        count += 1
    if count != expected or count == 0:
        raise ValueError("incomplete predictions")
    return {"changed_ids": mismatches, **errors}


def summarize(trials, split, n):
    summary = {}
    equivalent = True
    for readout in RECIPES:
        speeds = {}
        diagnostics = {}
        for version in VERSIONS:
            group = [t for t in trials if t["readout"] == readout and t["version"] == version]
            if sorted(t["round"] for t in group) != list(range(ROUNDS)):
                raise ValueError("missing or duplicate trial")
            times = [t["seconds"] for t in group]
            if not all(math.isfinite(x) and x > 0 for x in times):
                raise ValueError("invalid duration")
            speeds[version] = statistics.median(n / x for x in times)
            diagnostics[version] = {
                "median_load_s": statistics.median(t["load_s"] for t in group),
                "peak_cuda_bytes": max(t["peak_allocated_bytes"] for t in group),
                "peak_rss_kib": max(t["process_peak_rss_kib_linux"] for t in group),
                "changed_ids": sorted({i for t in group for i in t["changed_ids"]}),
                **{key: max(t[key] for t in group) for key in ERROR_LIMITS},
                "asgi_median_ms": {
                    key: statistics.median(t["asgi"][key] for t in group)
                    for key in ("p50_ms", "p95_ms")
                }
                if all(t["asgi"] for t in group)
                else None,
            }
            equivalent &= all(
                not t["changed_ids"]
                and all(0 <= t[key] <= limit for key, limit in ERROR_LIMITS.items())
                for t in group
            )
        ratio = speeds["candidate"] / speeds["baseline"]
        summary[readout] = {
            "rows_per_second": speeds,
            "ratio": ratio,
            "diagnostics": diagnostics,
            "historical_training_samples_s": group[0]["historical_training_samples_s"],
        }
    ratios = [d["ratio"] for d in summary.values()]
    gain = statistics.geometric_mean(ratios)
    passed = equivalent and min(ratios) >= 1 and gain >= 1.5
    return {
        "measurements": summary,
        "geometric_speedup": gain,
        "equivalent": equivalent,
        "target_met": passed,
        "test_gate_passed": split == "test" and n == 3080 and passed,
        "split": split,
        "rows": n,
    }


def http_sample(predictor, source):
    # 进程内单并发测量，排除网络传输。In-process ASGI, concurrency one, no network.
    from fastapi.testclient import TestClient

    from metiscraft.serve.server import create_app

    times = []
    with TestClient(create_app(predictor)) as client:
        for row in list(rows(source))[:21]:
            options = {o["id"]: o["text"] for o in row["question"]["options"]}
            spec = {"type": "choice", "criteria": options, "instructions": row["input"]["query"]}
            body = {"state": row["input"]["context"]["state"], "questions": {"intent": spec}}
            start = time.perf_counter()
            response = client.post("/v1/systemone", json=body)
            response.raise_for_status()
            times.append((time.perf_counter() - start) * 1000)
    times = sorted(times[1:])
    return {"p50_ms": statistics.median(times), "p95_ms": times[18], "samples_ms": times}


def worker(job):
    # 每轮只驻留一个模型。Each trial has a fresh interpreter and a single loaded model.
    import resource

    tmp = Path(job["tmp"])
    src = tmp / job["version"] / "src"
    sys.path.insert(0, str(src))
    import torch

    import metiscraft
    from metiscraft.cli import main as cli
    from metiscraft.config import load_recipe
    from metiscraft.serve.predictor import Predictor
    from metiscraft.trace import env_info, read_artifact_meta

    if not Path(metiscraft.__file__).is_relative_to(src):
        raise RuntimeError("worker imported a different checkout")
    torch.cuda.set_device(job["device"])
    if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("a BF16 CUDA device is required")
    if inspect.signature(Predictor.predict_records).parameters["batch_size"].default != 8:
        raise ValueError("the CLI must use batch size 8")
    artifact = Path(job["artifact"])
    recipe = load_recipe(Path(job["recipe"]))
    meta = read_artifact_meta(artifact)
    if (
        meta["recipe_sha256"] != recipe.sha256()
        or meta["base"]["identity"]["files"]["model.safetensors"] != WEIGHTS
        or meta["readout"] != recipe.readout.model_dump(mode="json")
        or meta["model"]["dtype"] != "bf16"
        or meta["model"]["max_length"] != recipe.model.max_length
        or meta["dataset"]["name"] != "banking77"
        or meta["dataset"]["version"] != recipe.data.version
        or not (artifact / "adapter").is_dir()
        or (artifact / "model").exists()
        or meta["train"]["steps"] <= 0
    ):
        raise ValueError(f"expected a trained, sealed {job['readout']} Banking77 artifact")
    calibration = artifact.parent / "calibration"
    identity = {
        "artifact": sha(artifact / "SHA256SUMS"),
        "calibration": sha(calibration / "SHA256SUMS"),
        "base": meta["base"]["identity"]["sha256"],
        "recipe": meta["recipe_sha256"],
    }
    torch.cuda.synchronize()
    start = time.perf_counter()
    predictor = Predictor.load(artifact, base_path=job["base"], calibration_dir=calibration)
    torch.cuda.synchronize()
    cold = time.perf_counter() - start
    embedding = predictor.model.backbone.get_input_embeddings().weight
    if (
        embedding.device.index != job["device"]
        or embedding.dtype != torch.bfloat16
        or predictor.meta["base_verification"] != "verified"
    ):
        raise RuntimeError("expected verified BF16 inference on the selected GPU")

    def run(source, out):
        if cli(["predict", str(artifact), str(source), "--output", str(out)]) != 0:
            raise RuntimeError("metiscraft predict failed")

    # 只替换加载步骤，计时包含读取、组批、前向、校准和文件写完。
    # Reuse the loaded model, measuring the CLI from JSONL input to completed output.
    with patch.object(Predictor, "load", return_value=predictor):
        run(tmp / "warmup.jsonl", tmp / "warm-output.jsonl")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        run(tmp / "input.jsonl", job["prediction"])
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    env = env_info()
    env.pop("conda_env", None)
    props = torch.cuda.get_device_properties(job["device"])
    env["gpu_uuid"] = str(getattr(props, "uuid", "unavailable"))
    env["device"] = job["device"]
    train = meta["train"]
    elapsed = train.get("last", {}).get("elapsed_s")
    samples = train.get("sample_presentations")
    save(
        Path(job["stats"]),
        {
            "identity": identity,
            "environment": env,
            "seconds": seconds,
            "load_s": cold,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "historical_training_samples_s": samples / elapsed if samples and elapsed else None,
            "asgi": http_sample(predictor, tmp / "warmup.jsonl") if job["http"] else None,
        },
    )


def benchmark(args):
    out = args.output.absolute()
    trials = []
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        candidate = snapshot(tmp)
        dataset = prepare(tmp, args.data_root, args.split)
        save(
            out / "manifest.json",
            {
                "start_utc": datetime.now(timezone.utc).isoformat(),
                "command": [sys.executable, *sys.argv],
                "working_directory": Path.cwd(),
                "baseline": BASELINE,
                "candidate": candidate,
                "dataset": dataset,
                "batch_size": 8,
                "warmup_rows": 64,
                "probability_atol": TOLERANCE,
                "raw_score_atol": RAW_SCORE_ATOL,
                "uncertainty_atol": TOLERANCE,
                "node": os.uname().nodename,
                "args": vars(args),
            },
        )
        identities = {}
        environment = None
        for readout, name in RECIPES.items():
            recipe = tmp / f"baseline/recipes/banking77/qwen3-0.6b-base_{name}.yaml"
            for i in range(ROUNDS):
                for version in VERSIONS if i % 2 == 0 else VERSIONS[::-1]:
                    stem = f"{readout}-{version}-{i}"
                    pred = out / f"{stem}.jsonl"
                    stats = out / f"{stem}.json"
                    job = {
                        "version": version,
                        "tmp": tmp,
                        "recipe": recipe,
                        "readout": readout,
                        "artifact": getattr(args, f"{readout}_artifact").absolute(),
                        "base": args.base_path.absolute(),
                        "device": args.device,
                        "http": args.http,
                        "prediction": pred,
                        "stats": stats,
                    }
                    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
                    payload = json.dumps(job, default=str)
                    cmd = [sys.executable, "-I", "-B", __file__, "--worker", payload]
                    with (out / f"{stem}.log").open("w") as log:
                        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=log)
                    trial = json.loads(stats.read_text())
                    if identities.setdefault(readout, trial["identity"]) != trial["identity"]:
                        raise ValueError("artifact changed across trials")
                    current = trial["environment"].copy()
                    current.pop("metiscraft")
                    if environment is not None and environment != current:
                        raise ValueError("runtime or device changed across trials")
                    environment = current
                    if sha(tmp / "input.jsonl") != dataset["input_sha256"]:
                        raise ValueError("input changed during the benchmark")
                    ref = out / f"{readout}-baseline-0.jsonl"
                    trial.update(compare(tmp / "input.jsonl", ref, pred, dataset["rows"]))
                    trial.update(version=version, readout=readout, round=i, output_sha256=sha(pred))
                    save(stats, trial)
                    trials.append(trial)
                    errors = " ".join(f"{key}={trial[key]:.6g}" for key in ERROR_LIMITS)
                    rate = dataset["rows"] / trial["seconds"]
                    print(f"{stem}: {rate:.2f} rows/s {errors}", flush=True)
    result = summarize(trials, args.split, dataset["rows"])
    save(out / "summary.json", result)
    print(json.dumps(result, indent=2))
    return 0 if result["target_met"] else 1


def main():
    if sys.argv[1:2] == ["--worker"]:
        worker(json.loads(sys.argv[2]))
        return 0
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    for arg in ("data-root", "base-path", "answer-artifact", "scalar-artifact", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--device", type=int, required=True, help="visible CUDA device index")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--http", action="store_true", help="measure optional in-process ASGI")
    args = parser.parse_args()
    if args.device < 0:
        parser.error("--device must be non-negative")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        code = benchmark(args)
    except BaseException as exc:
        save(args.output / "status.json", {"exit": 1, "error": str(exc)})
        raise
    save(args.output / "status.json", {"exit": code, "finished": True})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
