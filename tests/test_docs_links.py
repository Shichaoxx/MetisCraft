from importlib import import_module
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "attribute",
    [
        "data-metis-light-src",
        "data-metis-light-full-src",
        "data-metis-dark-src",
        "data-metis-dark-full-src",
    ],
)
def test_check_docs_requires_themed_image(tmp_path, monkeypatch, capsys, attribute):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    check_docs = import_module("check_docs")
    monkeypatch.setattr(check_docs, "SITE", tmp_path)

    page = tmp_path / "en" / "index.html"
    page.parent.mkdir()
    page.write_text(f'<aside {attribute}="../guide.webp"></aside>', encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        check_docs.main()
    assert error.value.code == 1
    assert "en/index.html: missing ../guide.webp" in capsys.readouterr().out

    (tmp_path / "guide.webp").touch()
    check_docs.main()
