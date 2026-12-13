"""核对双语配方目录与实际训练配置。Check the bilingual catalog against training recipes."""

from html.parser import HTMLParser
from importlib.resources import files
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


class Catalog(HTMLParser):
    def __init__(self, lang):
        super().__init__()
        self.page = ROOT / f"docs/{lang}/cookbook/index.md"
        self.rows = []
        self.options = {}
        self.feed(self.page.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "select":
            self.options[fields["name"]] = set()
            self.field = fields["name"]
        if tag == "option" and fields["value"]:
            self.options[self.field].add(fields["value"])
        if "data-recipe" in fields:
            self.rows.append((fields, []))
        if tag == "a" and self.rows and fields["href"].startswith("../../../recipes/"):
            self.rows[-1][1].append((self.page.parent / fields["href"]).resolve())


def test_cookbook_catalog():
    # 成对任务通过本地导入准备。The paired experiment uses a local import.
    registry = yaml.safe_load(files("metiscraft.data").joinpath("registry.yaml").read_text())[
        "datasets"
    ]
    registry["banking77_jevlike"] = {"judgment": "choice"}
    recipes = ROOT / "recipes"
    expected = set(recipes.rglob("*.yaml")) - {recipes / "banking77_jevlike/intents.yaml"}
    zh, en = Catalog("zh"), Catalog("en")
    assert [row for row, _ in zh.rows] == [row for row, _ in en.rows]
    for catalog, report in ((zh, "README.md"), (en, "README_en.md")):
        assert len(catalog.rows) == len(expected)
        assert {links[1] for _, links in catalog.rows} == expected
        for field in ("task", "readout", "evidence"):
            values = {item for row, _ in catalog.rows for item in row[f"data-{field}"].split()}
            assert catalog.options[field] == values
        for row, (details, path) in catalog.rows:
            assert details == path.with_name(report) and details.is_file()
            recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
            dataset = recipe["data"]["dataset"]
            assert row["data-recipe"] == dataset
            tasks = registry[dataset]["judgment"]
            expected_tasks = {tasks} if isinstance(tasks, str) else set(tasks)
            assert set(row["data-task"].split()) == expected_tasks
            readout = recipe["readout"]
            kind = readout["kind"]
            if kind == "candidate_scalar":
                kind = readout.get("layout", "list")
            assert row["data-readout"] == kind
