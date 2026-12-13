"""The ``metiscraft`` command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from itertools import groupby, islice
from pathlib import Path
from tempfile import TemporaryDirectory

from metiscraft import __version__


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _cmd_init(args: argparse.Namespace) -> None:
    from metiscraft.scaffold import init_project

    print(init_project(Path(args.directory), template=args.template))


def _cmd_recipe(args: argparse.Namespace) -> None:
    from metiscraft.config import load_recipe, resolve_paths

    recipe = load_recipe(args.recipe, args.overrides)
    if args.command == "train":
        from metiscraft.pipeline import run_recipe

        run = run_recipe(recipe)
        print(f"run: {run}")
        report = run / "report.md"
        if report.is_file():
            print(f"report: {report}")
        return
    recipe = recipe.model_copy(update={"paths": resolve_paths(recipe.paths)})
    if args.config_command == "check":
        from metiscraft.data.usage import validated_inputs
        from metiscraft.modeling.backbone import base_identity, resolve_base

        dv, runs = validated_inputs(recipe)
        base = base_identity(resolve_base(recipe.model.base, recipe.paths))
        result = {
            "dataset": f"{dv.name}@{dv.version}",
            "base_sha256": base["identity"]["sha256"],
            "runs_root": str(runs),
        }
    else:
        result = recipe.to_dict()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"# resolved_config_sha256 {recipe.sha256()}", file=sys.stderr)


def _data_root(args: argparse.Namespace):
    from metiscraft.config import Paths, require_path, resolve_paths

    return require_path(resolve_paths(Paths(data_root=args.data_root)), "data_root")


def _cmd_data_list(args: argparse.Namespace) -> None:
    from metiscraft.data.registry import load_registry
    from metiscraft.data.store import list_versions

    root = None
    try:
        root = _data_root(args)
    except ValueError:
        pass
    print(f"{'name':24} {'tier':9} {'judgment':24} {'converter':16} prepared")
    for name, entry in load_registry().items():
        prepared = ", ".join(v.version for v in list_versions(root, name)) if root else "-"
        judgment = ",".join(entry.judgments)
        converter = entry.converter or "(v0.2)"
        print(f"{name:24} {entry.tier:9} {judgment:24} {converter:16} {prepared or '-'}")


def _cmd_data(args: argparse.Namespace) -> None:
    from metiscraft.data.store import resolve_version

    command, root = args.data_command, _data_root(args)
    if command == "prepare":
        from metiscraft.data.prepare import prepare_dataset

        dv = prepare_dataset(args.name, root, max_rows=args.max_rows)
    elif command == "import":
        from metiscraft.data.local import import_dataset

        dv = import_dataset(Path(args.manifest), root)
    else:
        dv = resolve_version(root, args.name, args.version)
        if command == "verify":
            print(f"{dv.name}@{dv.version}: {dv.verify()} files verified")
        else:
            for row in dv.load(args.split, limit=args.n):
                print(json.dumps(row, ensure_ascii=False, indent=2))
        return
    print(f"{dv.name}@{dv.version} ready at {dv.root}")
    if command == "prepare":
        for role, info in dv.meta()["splits"].items():
            print(f"  {role:10} {info['rows']:>8} rows  from {info['from']}")


def _cmd_eval(args: argparse.Namespace) -> None:
    from metiscraft.evaluate.report import render_report
    from metiscraft.pipeline import evaluate_artifact

    results = evaluate_artifact(
        Path(args.artifact),
        args.dataset,
        version=args.version,
        splits=args.split,
        calibration_dir=Path(args.calibration) if args.calibration else None,
        max_eval=args.max_eval,
        allow_legacy_artifact=args.allow_legacy_artifact,
        base_path=args.base_path,
    )
    header = {"task": f"{args.dataset} evaluated with {args.artifact}"}
    print(render_report(header, results))
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def _cmd_inference(args: argparse.Namespace) -> None:
    from metiscraft.config import load_yaml
    from metiscraft.serve.predictor import Predictor

    predictor = Predictor.load(
        args.artifact,
        calibration_dir=args.calibration,
        base_path=args.base_path,
        allow_legacy_artifact=args.allow_legacy_artifact,
        task_map=load_yaml(args.task_map) if args.task_map else None,
    )
    if args.command == "predict":
        predict_jsonl(predictor, args.input, args.output)
    else:
        from metiscraft.serve.server import serve

        serve(predictor, host=args.host, port=args.port)


def predict_jsonl(predictor, source: Path, output: Path | None) -> None:
    from metiscraft.data.store import read_jsonl

    def results():
        # 按输入顺序分批，遇到请求时先发完前一批。Flush records before each request.
        for request, rows in groupby(read_jsonl(source), lambda r: "questions" in r):
            if request:
                yield from map(predictor.answer_request, rows)
            else:
                while batch := list(islice(rows, 8)):
                    yield from predictor.predict_records(batch)

    lines = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in results())
    if output is None:
        sys.stdout.writelines(lines)
    else:
        # 同盘暂存，全部写完再替换。Publish only complete output on the same filesystem.
        target = output.resolve()
        with TemporaryDirectory(dir=target.parent) as stage:
            pending = Path(stage) / "output.jsonl"
            with pending.open("x", encoding="utf-8") as out:
                if target.exists():
                    if not target.is_file():
                        raise ValueError(f"{target} is not a regular file")
                    pending.chmod(target.stat().st_mode & 0o777)
                out.writelines(lines)
            pending.replace(target)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metiscraft",
        description="Train Jev-style decision models with calibrated, typed judgments.",
    )
    parser.add_argument("--version", action="version", version=f"metiscraft {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("version", help="print the package version")
    p.set_defaults(func=lambda _: print(__version__))

    p = sub.add_parser("init", help="export a self-contained quickstart from the installed package")
    p.add_argument("directory", help="new project directory (must not exist)")
    p.add_argument("--template", choices=["quickstart"], default="quickstart")
    p.set_defaults(func=_cmd_init)

    p = sub.add_parser("config", help="inspect recipes")
    config_sub = p.add_subparsers(dest="config_command", required=True)
    for group, cmd, description in (
        (config_sub, "show", "print the resolved recipe"),
        (config_sub, "check", "verify local data and base identity without training"),
        (sub, "train", "train, calibrate and evaluate one recipe"),
    ):
        p = group.add_parser(cmd, help=description)
        p.add_argument("recipe", help="recipe YAML file")
        p.add_argument("overrides", nargs="*", help="a.b=value overrides")
        p.set_defaults(func=_cmd_recipe)

    for cmd, func, help_text in (
        ("eval", _cmd_eval, "evaluate a sealed artifact on a prepared dataset"),
        ("predict", _cmd_inference, "answer records or official requests from a JSONL file"),
        ("serve", _cmd_inference, "serve an artifact over HTTP (POST /v1/systemone)"),
    ):
        p = sub.add_parser(cmd, help=help_text)
        p.set_defaults(func=func)
        p.add_argument("artifact", help="artifact directory of a run")
        p.add_argument("--calibration", help="calibration directory (default: the run's)")
        p.add_argument("--base-path", help="verified base directory after a path migration")
        p.add_argument(
            "--allow-legacy-artifact", action="store_true", help="load an unverified /1 base"
        )
        if cmd == "eval":
            p.add_argument("dataset", help="registered dataset name")
            p.add_argument("--version", help="dataset version (default: the only one)")
            p.add_argument("--split", nargs="+", default=["dev"], help="splits to evaluate")
            p.add_argument("--max-eval", type=_positive_int, help="cap rows per split")
            p.add_argument("--output", help="also write the metrics as JSON here")
            continue
        p.add_argument(
            "--task-map", help="YAML mapping request question names to artifact task IDs"
        )
        if cmd == "predict":
            p.add_argument("input", type=Path, help="JSONL of records or /v1/systemone requests")
            p.add_argument("--output", type=Path, help="write results here instead of stdout")
        else:
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8000)

    p = sub.add_parser("data", help="registered datasets")
    data_sub = p.add_subparsers(dest="data_command", required=True)
    for cmd, help_text in (
        ("import", "validate and seal local Record JSONL splits"),
        ("list", "list registered datasets and prepared versions"),
        ("prepare", "download, convert and write a dataset version"),
        ("verify", "check a prepared version against its SHA256SUMS"),
        ("show", "print records from a prepared split"),
    ):
        q = data_sub.add_parser(cmd, help=help_text)
        q.set_defaults(func=_cmd_data_list if cmd == "list" else _cmd_data)
        q.add_argument("--data-root", help="data root (default: paths.data_root)")
        if cmd == "import":
            q.add_argument("manifest", help="local dataset manifest YAML")
        elif cmd != "list":
            q.add_argument("name", help="registered dataset name")
        if cmd == "prepare":
            q.add_argument(
                "--max-rows",
                type=_positive_int,
                help="cap rows per upstream split (subset version)",
            )
        if cmd in ("verify", "show"):
            q.add_argument("--version", help="dataset version (default: the only one)")
        if cmd == "show":
            q.add_argument("--split", default="dev")
            q.add_argument("-n", type=_positive_int, default=2)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0
