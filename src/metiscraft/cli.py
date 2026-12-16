"""The ``metiscraft`` command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from metiscraft import __version__


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _cmd_init(args: argparse.Namespace) -> None:
    from metiscraft.scaffold import init_project

    print(init_project(Path(args.directory), template=args.template))


def _cmd_recipe(args: argparse.Namespace) -> None:
    from metiscraft.config import Recipe, load_recipe, resolve_paths

    if args.command == "config" and args.config_command == "schema":
        print(json.dumps(Recipe.model_json_schema(), indent=2))
        return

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


def _cmd_data_list(root: Path | None) -> None:
    from metiscraft.data.registry import load_registry
    from metiscraft.data.store import list_versions

    print(f"{'name':24} {'tier':9} {'judgment':24} {'converter':16} prepared")
    for name, entry in load_registry().items():
        prepared = ", ".join(v.version for v in list_versions(root, name)) if root else "-"
        judgment = ",".join(entry.judgments)
        converter = entry.converter or "(v0.2)"
        print(f"{name:24} {entry.tier:9} {judgment:24} {converter:16} {prepared or '-'}")


def _cmd_data(args: argparse.Namespace) -> None:
    from metiscraft.config import Paths, require_path, resolve_paths
    from metiscraft.data.store import resolve_version

    paths = resolve_paths(Paths(data_root=args.data_root))
    if args.data_command == "list":
        return _cmd_data_list(paths.data_root)
    command, root = args.data_command, require_path(paths, "data_root")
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
            for row in dv.iter_rows(args.split, limit=args.n):
                print(json.dumps(row, ensure_ascii=False, indent=2))
        return
    print(f"{dv.name}@{dv.version} ready at {dv.root}")
    if command == "prepare":
        for role, info in dv.meta()["splits"].items():
            print(f"  {role:10} {info['rows']:>8} rows  from {info['from']}")


def _cmd_report(args: argparse.Namespace) -> None:
    from metiscraft.data.store import read_jsonl
    from metiscraft.evaluate.metrics import classification_report

    if args.output and args.output.resolve() == args.input.resolve():
        raise ValueError("report output must differ from its input")
    report = classification_report(read_jsonl(args.input))
    _write_json(args.output, report)


def _cmd_inference(args: argparse.Namespace) -> None:
    from metiscraft.config import load_yaml
    from metiscraft.serve.predictor import Predictor

    options = dict(
        calibration_dir=args.calibration,
        base_path=args.base_path,
        allow_legacy_artifact=args.allow_legacy_artifact,
    )
    if args.command == "eval":
        from metiscraft.evaluate.report import render_report
        from metiscraft.pipeline import evaluate_artifact

        results = evaluate_artifact(
            args.artifact,
            args.dataset,
            version=args.version,
            splits=args.split,
            max_eval=args.max_eval,
            batch_size=args.batch_size or 8,
            **options,
        )
        header = {"task": f"{args.dataset} evaluated with {args.artifact}"}
        print(render_report(header, results))
        if args.output:
            _write_json(args.output, results)
        return

    task_map = load_yaml(args.task_map) if args.task_map else None
    predictor = Predictor.load(args.artifact, task_map=task_map, **options)
    if args.command == "predict":
        predict_jsonl(predictor, args.input, args.output, args.batch_size)
    else:
        from metiscraft.serve.server import serve

        serve(predictor, host=args.host, port=args.port)


def predict_jsonl(
    predictor, source: Path, output: Path | None, batch_size: int | None = None
) -> None:
    from metiscraft.data.store import read_jsonl
    from metiscraft.evaluate.infer import batches

    def results():
        # 保留默认调用签名，显式批量也用于单个请求内的多道题。
        # Keep default calls compatible and honor explicit limits within each request.
        opts = {} if batch_size is None else {"batch_size": batch_size}
        for request, rows in groupby(read_jsonl(source), lambda r: "questions" in r):
            if request:
                for row in rows:
                    yield predictor.answer_request(row, **opts)
            else:
                for batch in batches(rows, opts.get("batch_size", 8)):
                    yield from predictor.predict_records(batch, **opts)

    _write_lines(
        output, (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in results())
    )


def _write_json(output: Path | None, value: dict) -> None:
    _write_lines(output, [json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"])


def _write_lines(output: Path | None, lines: Iterable[str]) -> None:
    if output is None:
        return sys.stdout.writelines(lines)
    # 同盘暂存，全部写完再替换。Publish only complete output on the same filesystem.
    target = output.resolve()
    with TemporaryDirectory(dir=target.parent) as stage:
        pending = Path(stage) / "output"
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

    # 同一命令族共用处理器，子命令只声明自身参数。
    # Share handlers within command families and declare only their own options.
    def command(name, help_text, handler, group=sub):
        child = group.add_parser(name, help=help_text)
        child.set_defaults(func=handler)
        return child.add_argument

    command("version", "print the package version", lambda _: print(__version__))
    init = command("init", "export a self-contained quickstart", _cmd_init)
    init("directory", help="new project directory (must not exist)")
    init("--template", choices=["quickstart"], default="quickstart")

    config = sub.add_parser("config", help="inspect recipes")
    recipes = config.add_subparsers(dest="config_command", required=True)
    command("schema", "print the recipe JSON Schema", _cmd_recipe, recipes)
    for add in (
        command("show", "print the resolved recipe", _cmd_recipe, recipes),
        command("check", "verify local data and base without training", _cmd_recipe, recipes),
        command("train", "train, calibrate and evaluate one recipe", _cmd_recipe),
    ):
        add("recipe", help="recipe YAML file")
        add("overrides", nargs="*", help="a.b=value overrides")

    report = command("report", "inspect saved errors by class", _cmd_report)
    report("input", type=Path, help="eval/<split>.predictions.jsonl")
    evaluate = command("eval", "evaluate an artifact on prepared data", _cmd_inference)
    predict = command("predict", "answer records or requests", _cmd_inference)
    serve = command("serve", "serve HTTP (POST /v1/systemone)", _cmd_inference)
    for add in (evaluate, predict, serve):
        add("artifact", type=Path, help="artifact directory of a run")
        add("--calibration", type=Path, help="calibration directory (default: the run's)")
        add("--base-path", help="verified base directory after migration")
        add("--allow-legacy-artifact", action="store_true", help="load an unverified /1 base")
    for add in (evaluate, predict):
        add("--batch-size", type=_positive_int, help="questions per batch (default: 8)")
    for add in (evaluate, predict, report):
        add("--output", type=Path, help="destination file for JSON or JSONL")
    for add in (predict, serve):
        add("--task-map", help="YAML mapping question names to artifact task IDs")
    evaluate("dataset", help="registered dataset name")
    evaluate("--split", nargs="+", default=["dev"], help="splits to evaluate")
    evaluate("--max-eval", type=_positive_int, help="cap rows per split")
    predict("input", type=Path, help="JSONL of records or /v1/systemone requests")
    serve("--host", default="127.0.0.1")
    serve("--port", type=int, default=8000)

    data = sub.add_parser("data", help="registered datasets")
    datasets = data.add_subparsers(dest="data_command", required=True)
    local = command("import", "validate and seal local Record splits", _cmd_data, datasets)
    listing = command("list", "list datasets and versions", _cmd_data, datasets)
    prepare = command("prepare", "download and convert a dataset", _cmd_data, datasets)
    verify = command("verify", "check a dataset against SHA256SUMS", _cmd_data, datasets)
    show = command("show", "print records from a prepared split", _cmd_data, datasets)
    for add in (local, listing, prepare, verify, show):
        add("--data-root", help="data root (default: paths.data_root)")
    for add in (prepare, verify, show):
        add("name", help="registered dataset name")
    for add in (verify, show, evaluate):
        add("--version", help="dataset version (default: the only one)")
    local("manifest", help="local dataset manifest YAML")
    prepare("--max-rows", type=_positive_int, help="cap rows per source split (subset version)")
    show("--split", default="dev")
    show("-n", type=_positive_int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0
