"""统计安装包有效 Python 行数。Count package lines excluding comments and docstrings."""

from __future__ import annotations

import argparse
import ast
import io
import json
import subprocess
import tokenize as t
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/metiscraft")
BASELINE = "3858671ca2253bd7866d405c7b3425690c66ce5d"
SKIP = {t.COMMENT, t.INDENT, t.DEDENT, t.NL, t.NEWLINE, t.ENDMARKER, t.ENCODING}


def effective_lines(source: str) -> int:
    # 仅移除真正的文档字符串，保留多行数据和行尾注释前的代码。
    # Discard actual docstrings, preserving literal data and code before comments.
    docs = [
        node.body[0].value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and ast.get_docstring(node, clean=False) is not None
    ]
    spans = {
        line: (
            d.col_offset if line == d.lineno else 0,
            d.end_col_offset if line == d.end_lineno else None,
        )
        for d in docs
        for line in range(d.lineno, d.end_lineno + 1)
    }
    source_lines = source.split("\n")
    lines = set()
    for token in t.generate_tokens(io.StringIO(source).readline):
        if token.type in SKIP:
            continue
        line, col = token.start
        if token.type == t.STRING and line in spans:
            # AST 按 UTF-8 字节定位，tokenize 按字符定位。Match byte and character offsets.
            start, end = spans[line]
            offset = len(source_lines[line - 1][:col].encode())
            if offset >= start and (end is None or offset < end):
                continue
        lines.update(range(token.start[0], token.end[0] + 1))
    return len(lines)


def sources(ref):
    paths = ("src/metiscraft", "tests", "scripts", "recipes", "docs")
    if ref:
        # 单次读取 Git 快照，不切换分支。Read the reference in one pass without checking it out.
        archive = subprocess.check_output(
            [
                "git",
                "archive",
                "--format=zip",
                ref,
                "--",
                *(f"{d}/*.py" for d in paths),
                "docs/assets/*.js",
                "docs/assets/*.css",
                "docs/site.css",
            ],
            cwd=ROOT,
        )
        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            for name in package.namelist():
                if not name.endswith("/"):
                    yield Path(name), package.read(name)
    else:
        for directory in paths:
            for path in (ROOT / directory).rglob("*.py"):
                yield path.relative_to(ROOT), path.read_bytes()
        for pattern in ("docs/assets/*.js", "docs/assets/*.css", "docs/site.css"):
            for path in ROOT.glob(pattern):
                yield path.relative_to(ROOT), path.read_bytes()


def measure(ref=None):
    groups, outside = Counter(), Counter()
    count = 0
    for path, data in sources(ref):
        if path.is_relative_to(PACKAGE):
            name = path.relative_to(PACKAGE)
            groups[name.parts[0] if len(name.parts) > 1 else "top"] += effective_lines(
                data.decode()
            )
            count += 1
        elif path.suffix == ".py":
            outside[path.parts[0] + "_python"] += effective_lines(data.decode())
        elif path.parent in (Path("docs/assets"), Path("docs")):
            # 网页按未压缩字节单列，排除第三方依赖和生成图。List authored CSS/JS bytes separately.
            outside["site_js_css_bytes"] += len(data)
    return {
        "total": sum(groups.values()),
        "files": count,
        "components": dict(groups),
        "excluded": dict(outside),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="require at least one third fewer lines"
    )
    args = parser.parse_args()
    baseline, current = measure(BASELINE), measure()
    limit = baseline["total"] * 2 // 3
    print(
        json.dumps(
            {
                "baseline_commit": BASELINE,
                "baseline": baseline,
                "current": current,
                "limit": limit,
                "stretch": baseline["total"] // 2,
                "remaining": max(0, current["total"] - limit),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if args.check and not 0 < current["total"] <= limit:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
