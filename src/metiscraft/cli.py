"""The ``metiscraft`` command."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from collections.abc import Iterable, Sequence
from importlib import resources
from itertools import groupby
from pathlib import Path
from uuid import uuid4

from metiscraft import DEFAULT_BATCH_SIZE, __version__, _require
from metiscraft.scaffold import init_project


def _positive_int(value: str) -> int:
    if (result := int(value)) <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _cmd_recipe(args: argparse.Namespace) -> None:
    from metiscraft.config import Recipe, load_recipe

    if getattr(args, "config_command", None) == "schema":
        return print(json.dumps(Recipe.model_json_schema(), indent=2))

    recipe = load_recipe(args.recipe, args.overrides)
    if args.command == "train":
        from metiscraft.pipeline import run_recipe

        run = run_recipe(recipe)
        print(f"run: {run}")
        if (report := run / "report.md").is_file():
            print(f"report: {report}")
        return
    recipe = recipe._resolved()
    if args.config_command == "check":
        from metiscraft.data.usage import validated_inputs
        from metiscraft.modeling.backbone import base_identity, resolve_base

        dv, runs = validated_inputs(recipe)
        base = resolve_base(recipe.model.base, recipe.paths)
        sha = base_identity(base)["identity"]["sha256"]
        result = dict(dataset=f"{dv.name}@{dv.version}", base_sha256=sha, runs_root=str(runs))
    else:
        result = recipe.to_dict()
    _emit(None, [result], allow_nan=True)
    print(f"# resolved_config_sha256 {recipe.sha256()}", file=sys.stderr)


def _cmd_data(args: argparse.Namespace) -> None:
    from metiscraft.config import Paths, require_path, resolve_paths
    from metiscraft.data import local, prepare, registry, store

    paths = resolve_paths(Paths(data_root=args.data_root))
    if args.data_command == "list":
        line = "{:24} {:9} {:24} {:16} {}".format
        print(line("name", "tier", "judgment", "converter", "prepared"))
        for name, entry in registry.load_registry().items():
            versions = store.list_versions(paths.data_root, name) if paths.data_root else ()
            fields = name, entry.tier, ",".join(entry.judgments), entry.converter or "(v0.2)"
            print(line(*fields, ", ".join(v.version for v in versions) or "-"))
        return
    command, root = args.data_command, require_path(paths, "data_root")
    if command == "prepare":
        dv = prepare.prepare_dataset(args.name, root, max_rows=args.max_rows)
    elif command == "import":
        dv = local.import_dataset(Path(args.manifest), root)
    else:
        dv = store.resolve_version(root, args.name, args.version)
        if command == "verify":
            return print(f"{dv.name}@{dv.version}: {dv.verify()} files verified")
        return _emit(None, dv.iter_rows(args.split, limit=args.n), allow_nan=True)
    print(f"{dv.name}@{dv.version} ready at {dv.root}")
    if command == "prepare":
        for role, info in dv.meta()["splits"].items():
            print(f"  {role:10} {info['rows']:>8} rows  from {info['from']}")


def _cmd_inference(args: argparse.Namespace) -> None:
    if args.command == "report":
        from metiscraft.data.store import read_jsonl
        from metiscraft.evaluate.metrics import classification_report

        if args.output and args.output.resolve() == args.input.resolve():
            raise ValueError("report output must differ from its input")
        return _emit(args.output, [classification_report(read_jsonl(args.input))])

    options = dict(calibration_dir=args.calibration, base_path=args.base_path)
    options["allow_legacy_artifact"] = args.allow_legacy_artifact
    if args.command == "eval":
        from metiscraft.pipeline import evaluate_artifact, render_report

        options.update(version=args.version, splits=args.split, max_eval=args.max_eval)
        options.update(batch_size=args.batch_size or DEFAULT_BATCH_SIZE, output_dir=args.output_dir)
        results = evaluate_artifact(args.artifact, args.dataset, **options)
        header = {"task": f"{args.dataset} evaluated with {args.artifact}"}
        print(render_report(header, results))
        if args.output:
            _emit(args.output, [results])
        return

    from metiscraft.config import load_yaml
    from metiscraft.serve.predictor import Predictor

    options["task_map"] = load_yaml(args.task_map) if args.task_map else None
    predictor = Predictor.load(args.artifact, **options)
    if args.command == "predict":
        return predict_jsonl(predictor, args.input, args.output, args.batch_size)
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
                yield from (predictor.answer_request(row, **opts) for row in rows)
            else:
                for batch in batches(rows, opts.get("batch_size", DEFAULT_BATCH_SIZE)):
                    yield from predictor.predict_records(batch, **opts)

    _emit(output, results(), indent=None)


def _emit(
    output: Path | None, rows: Iterable[dict], *, indent: int | None = 2, allow_nan: bool = False
) -> None:
    encode = json.JSONEncoder(indent=indent, ensure_ascii=False, allow_nan=allow_nan).encode
    lines = (encode(row) + "\n" for row in rows)
    if output is None:
        return sys.stdout.writelines(lines)
    # 同目录写入并同步，避免跨目录替换后再清理暂存目录。Sync a sibling before replacing.
    target = output.resolve()
    mode = target.stat().st_mode if target.exists() else 0
    _require(not mode or stat.S_ISREG(mode), f"{target} is not a regular file")
    pending = target.with_name(f".metiscraft-{uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(pending, flags, mode & 0o777 if mode else 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.writelines(lines)
            out.flush()
            size = out.tell()
            os.fsync(fd)
        # 先核对关闭后的长度，短写时保留旧文件。Reject short writes before replacing.
        staged = pending.stat()
        if staged.st_size != size:
            raise OSError(f"{target}: output size changed before replacement")
        if mode and staged.st_mode & 0o777 != mode & 0o777:
            pending.chmod(mode & 0o777)
        pending.replace(target)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    # 共享盘可能在替换后丢失写入。Detect lost writes after a shared filesystem rename.
    saved = target.stat()
    valid = saved.st_size == size and (not mode or saved.st_mode & 0o777 == mode & 0o777)
    _require(valid, f"{target}: output size or permissions changed during replacement", OSError)


def build_parser() -> argparse.ArgumentParser:
    """共用一份命令和参数清单，按声明顺序保留帮助布局。Build help in declaration order."""
    text = resources.files("metiscraft").joinpath("commands.json").read_text("utf-8")
    spec = json.loads(text.replace("{batch_size}", str(DEFAULT_BATCH_SIZE)))
    parser = argparse.ArgumentParser(prog="metiscraft", description=spec["description"])
    parser.add_argument("--version", action="version", version=f"metiscraft {__version__}")
    handlers = dict(config=_cmd_recipe, train=_cmd_recipe, data=_cmd_data)
    handlers["version"] = lambda args: print(__version__)
    handlers["init"] = lambda args: print(init_project(args.directory, args.template))
    groups = {"": parser.add_subparsers(dest="command", required=True)}
    commands = {}
    for path, help_text in spec["commands"].items():
        parent, _, name = path.rpartition(" ")
        cmd = commands[path] = groups[parent].add_parser(name, help=help_text)
        cmd.set_defaults(func=handlers.get(parent or name, _cmd_inference))
        if path in ("config", "data"):
            groups[path] = cmd.add_subparsers(dest=f"{path}_command", required=True)

    # 导出组复用评测解析器，两个输出参数互斥。Bind both export options to one exclusive group.
    commands["eval export"] = commands["eval"].add_mutually_exclusive_group()
    types = dict(path=Path, int=int, positive=_positive_int)
    for name, paths, options in spec["arguments"]:
        if "type" in options:
            options["type"] = types[options["type"]]
        for path in paths:
            commands[path].add_argument(name, **options)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0
