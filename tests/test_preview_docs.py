"""只用小型页面验证离线副本。Test the offline copy without running the site builder."""

import json
import shutil
from pathlib import Path

import pytest

from scripts.preview_docs import local_url, preview

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "/review/metis/"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("../..", "../../index.html"),
        ("../kev/#query", "../kev/index.html#query"),
        (PREFIX + "zh/?view=lab#paired", "../../index.html?view=lab#paired"),
        (PREFIX + "assets/a%20b.svg", "../../../assets/a%20b.svg"),
        ("#候选", "#候选"),
        ("https://github.com/Shichaoxx/MetisCraft", "https://github.com/Shichaoxx/MetisCraft"),
    ],
)
def test_offline_paths(url, expected):
    assert local_url(url, "zh/jevlike/tev1/index.html", PREFIX) == expected


def test_preview_build_and_failed_refresh(tmp_path):
    # 复用真实脚本与实测数据，避免模拟代码和实际站点脱节。
    # Exercise the actual scripts and candidate record in a minimal two-language site.
    source = tmp_path / "site"
    output = tmp_path / "offline copy"
    assets = source / "assets"
    for path in (
        "assets/candidate-edit.js",
        "assets/home.js",
        "examples/candidate-edit.json",
        "visuals/figures/choice-readout.svg",
    ):
        target = assets / (
            path.removeprefix("assets/") if path.startswith("assets/") else "docs/" + path
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "docs" / path, target)
    (assets / "katex/fonts").mkdir(parents=True)
    (assets / "katex/fonts/sample.woff2").write_bytes(b"font")
    (assets / "katex/katex.min.css").write_text("url(fonts/sample.woff2)")
    (assets / "language-map.js").write_text(f'window.MAP={{"{PREFIX}zh/":{{}}}};')
    (source / "index.html").write_text('<meta content="0; url=zh/">')
    for lang, partner in [("zh", "en"), ("en", "zh")]:
        folder = source / lang
        worker = folder / "assets/javascripts/workers/search.js"
        worker.parent.mkdir(parents=True)
        worker.write_text("self.test = true")
        (folder / "search.json").write_text('{"items":[{"location":"#paired"}]}')
        (folder / "index.html").write_text(
            f'<p class="home-eyebrow">Metis</p><a href="{PREFIX}{partner}/" hreflang="{partner}">'
            f'</a><svg><use href="{PREFIX}assets/docs/visuals/figures/choice-readout.svg#readout">'
            f'</use></svg><img data-metis-dark-src="{PREFIX}assets/night.png">'
            '<script id="__config" type="application/json">{}</script>'
        )
    preview(source, output)
    assert "url=zh/index.html" in (output / "index.html").read_text()
    for lang, partner in [("zh", "en"), ("en", "zh")]:
        folder = output / lang
        home = (folder / "index.html").read_text()
        interactive = (folder / "interactive.html").read_text()
        assert 'href="interactive.html"' in home and 'href="index.html"' in interactive
        assert f'href="../{partner}/interactive.html"' in interactive
        assert '<g id="readout"' in home and "<use " not in home
        assert 'data-metis-dark-src="../assets/night.png"' in home
        assert 'src="./preview-search.js"' in interactive
        assert "createObjectURL" in (folder / "preview-search.js").read_text()
        payload = (folder / "search.js").read_text().split("=", 1)[1].rstrip(";\n")
        assert json.loads(payload)["items"][0]["location"] == "index.html#paired"
    assert "url(data:font/woff2" in (output / "assets/katex/katex.min.css").read_text()
    assert "fetch(" not in (output / "assets/candidate-edit.js").read_text()
    assert "fetch(" in (assets / "candidate-edit.js").read_text()
    assert "interactive.html" in (output / "assets/home.js").read_text()
    assert not (source / "zh/interactive.html").exists()

    # 刷新遇到损坏的输入时，旧预览必须仍然可用。Preserve a working preview on failure.
    before = (output / "zh/index.html").read_bytes()
    (assets / "candidate-edit.js").write_text("")
    with pytest.raises(ValueError, match="Candidate exercise changed"):
        preview(source, output)
    assert (output / "zh/index.html").read_bytes() == before
    with pytest.raises(FileExistsError):
        preview(source, assets)
