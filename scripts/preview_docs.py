"""从已构建站点生成可离线浏览的副本。Make a relocatable file:// copy of the built site."""

from __future__ import annotations

import base64
import json
import posixpath
import re
import shutil
import tempfile
from html import escape, unescape
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

BUILD = Path(__file__).resolve().parents[1] / "build"
ORIGIN = "https://shichaoxx.github.io"
MARKER = ".metis-preview"
LINK = re.compile(
    r'((?:\s(?:src|href|srcset|data-metis-(?:dark|light)-(?:full-)?src)="|'
    r'content="0;\s*url=|location\.replace\("))([^"]*)(")'
)


def local_url(value: str, source: str, prefix: str) -> str:
    """保留查询和锚点，补齐目录首页。Resolve directory pages and preserve query and fragment."""
    if value.startswith("#"):
        return value
    url = urlsplit(urljoin(ORIGIN + prefix + source, value))
    if f"{url.scheme}://{url.netloc}" != ORIGIN or not url.path.startswith(prefix):
        return value
    target = unquote(url.path[len(prefix) :])
    if ".." in target.split("/"):
        raise ValueError(f"Invalid preview path {value}")
    if not target or target.endswith("/"):
        target += "index.html"
    path = quote(posixpath.relpath(target, posixpath.dirname(source) or "."))
    return url._replace(scheme="", netloc="", path=path).geturl()


def offline_search(directory: Path) -> None:
    # Zensical 在 file: 下读取 search.js，用 Blob 避免跨源加载 Worker。
    # Zensical expects search.js on file: URLs. Supply its own worker via a Blob.
    index = json.loads((directory / "search.json").read_text("utf-8"))
    for item in index["items"]:
        route, anchor, fragment = item["location"].partition("#")
        if not route or route.endswith("/"):
            route += "index.html"
        item["location"] = route + anchor + fragment
    (directory / "search.js").write_text(
        "window.__index=" + json.dumps(index, ensure_ascii=False) + ";\n", "utf-8"
    )
    (worker,) = directory.glob("assets/javascripts/workers/search*.js")
    code = json.dumps(worker.read_text("utf-8"))
    (directory / "preview-search.js").write_text(
        '(() => {const node = document.getElementById("__config");\n'
        "const config = JSON.parse(node.textContent);\n"
        f"config.search = URL.createObjectURL(new Blob([{code}],"
        '{type:"application/javascript"}));\n'
        'config.base = new URL("./", document.currentScript.src).href;\n'
        "node.textContent = JSON.stringify(config);})();\n",
        "utf-8",
    )


def offline_assets(assets: Path) -> None:
    # 在副本中直接复用原始实验数据，避免 file: 下的 fetch。
    # Embed the archived experiment in the copied script to avoid fetching local JSON.
    candidate = assets / "candidate-edit.js"
    record = json.loads((assets / "docs/examples/candidate-edit.json").read_text("utf-8"))
    script, count = re.subn(
        r"const response = await fetch\(source.href\);.*?const record = await response.json\(\);",
        lambda _: "const record = " + json.dumps(record) + ";",
        candidate.read_text("utf-8"),
        flags=re.S,
    )
    if count != 1:
        raise ValueError("Candidate exercise changed, check offline loading")
    candidate.write_text(script, "utf-8")
    home = assets / "home.js"
    switch = 'new URLSearchParams(location.search).get("view") === "lab"'
    script = home.read_text("utf-8")
    if switch not in script:
        raise ValueError("Missing interactive homepage switch")
    home.write_text(
        script.replace(switch, switch + ' || location.pathname.endsWith("/interactive.html")'),
        "utf-8",
    )

    # 本地字体受同源限制。Inline KaTeX fonts so they also work under file:.
    css = assets / "katex/katex.min.css"

    def font(match):
        path = css.parent / match[1]
        payload = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"url(data:font/{path.suffix[1:]};base64,{payload})"

    css.write_text(re.sub(r"url\((fonts/[^)]+)\)", font, css.read_text("utf-8")), "utf-8")


def render(root: Path) -> None:
    assets = root / "assets"
    offline_assets(assets)
    # 从构建产物读取站点前缀，支持自定义 Pages 子目录。
    # Read the deployed prefix from the build so customized base paths work.
    mapping = json.loads(
        (assets / "language-map.js").read_text("utf-8").split("=", 1)[1].rstrip(";\n")
    )
    prefix = next(path[:-3] for path in mapping if path.endswith("/zh/"))
    sprite = (assets / "docs/visuals/figures/choice-readout.svg").read_text("utf-8")
    group = sprite[sprite.index('<g id="readout"') : sprite.rindex("</svg>")]
    for lang in ("en", "zh"):
        offline_search(root / lang)
    for page in list(root.rglob("*.html")):
        source = page.relative_to(root).as_posix()
        html = page.read_text("utf-8")
        html = LINK.sub(
            lambda m, source=source: (
                m[1] + escape(local_url(unescape(m[2]), source, prefix)) + m[3]
            ),
            html,
        )
        # 站内语言切换的静态链接已指向配对页。Use the rewritten static language links.
        html = re.sub(r'<script src="[^"]*/language-map.js"></script>', "", html)
        # 离线保留语言与仓库链接，禁用站点地图和 GitHub 动态请求。
        # Keep static links without cross-origin sitemap or repository requests.
        html = re.sub(r'<link rel="alternate"[^>]*>', "", html)
        html = html.replace(' data-md-component="source"', "")
        scope = posixpath.relpath(".", posixpath.dirname(source) or ".") + "/"
        html = html.replace(f'new URL("{prefix}",location)', f'new URL("{scope}",location)')
        if 'id="__config"' in html:
            base = posixpath.relpath(source.split("/")[0], posixpath.dirname(source))
            html = re.sub(
                r'(<script id="__config".*?</script>)',
                rf'\1<script src="{base}/preview-search.js"></script>',
                html,
                flags=re.S,
            )
        if source in ("zh/index.html", "en/index.html"):
            # 浏览器限制跨文件 SVG 引用。Inline the original SVG group for both previews.
            html = re.sub(
                r'<use href="[^"]*/choice-readout.svg#readout"></use>', lambda _: group, html
            )
            zh = source.startswith("zh")
            other = "切换到交互版" if zh else "Interactive preview"
            back = "切换到阅读版" if zh else "Reading preview"
            eyebrow = '<p class="home-eyebrow">'
            lab = html.replace(eyebrow, eyebrow + f'<a href="index.html">{back}</a> · ')
            lab = re.sub(r'index\.html(" hreflang=)', r"interactive.html\1", lab)
            page.with_name("interactive.html").write_text(lab, "utf-8")
            html = html.replace(eyebrow, eyebrow + f'<a href="interactive.html">{other}</a> · ')
        page.write_text(html, "utf-8")


def preview(site: Path, output: Path) -> None:
    """仅替换可识别的副本，生成失败时保留旧版。Replace only a complete, known preview."""
    if not (site / "index.html").is_file():
        raise FileNotFoundError("Build the site with python scripts/build_docs.py first")
    if output.is_symlink() or (output.exists() and not (output / MARKER).is_file()):
        raise FileExistsError(f"Refusing to overwrite unrelated files in {output}")
    if site.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(
        site.resolve()
    ):
        raise ValueError("The source site and preview must be separate")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = shutil.copytree(site, Path(temp) / "next")
        render(stage)
        (stage / MARKER).touch()
        old = Path(temp) / "previous"
        if output.exists():
            output.rename(old)
        try:
            stage.rename(output)
        except OSError:
            if old.exists():
                old.rename(output)
            raise


if __name__ == "__main__":
    preview(BUILD / "documentation/site", BUILD / "preview")
    for language in ("zh", "en"):
        for name in ("index.html", "interactive.html"):
            print((BUILD / "preview" / language / name).as_uri())
